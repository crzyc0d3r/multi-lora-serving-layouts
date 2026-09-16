# multi-lora-serving-layouts

One hundred fine-tuned variants of a 7B model occupy about **1.5 TB** as merged
weights, or about **19 GB** when they share one base model. This project makes
that difference measurable: the memory arithmetic, a worker-pool simulation you
can run on a laptop, and the real training, deployment and benchmark scripts for
testing both layouts on actual GPUs.

## What this is and why

A rank-8 LoRA adapter is roughly 40 MB of task-specific weights. Merging it into
the base model produces another complete 15.2 GB copy. Do that a hundred times
and the catalogue no longer fits on any single card, while the same hundred
adapters beside one shared base leave about 60 GB of an 80 GB GPU free for KV
cache.

Memory is the obvious saving, but **worker reuse is the one that shows up on the
invoice**. A one-endpoint-per-variant layout creates one scaling pool per
variant, each with its own workers, cold starts and idle capacity. An idle worker
holding the extraction model cannot answer a request for the SQL model, so that
request starts another worker while the first GPU sits unused. A shared endpoint
routes every request into the same pool, and the pool grows with traffic rather
than with the size of the catalogue.

The four ways to lay this out:

| Layout | Base model | Worker pool | Adding a variant costs |
| --- | --- | --- | --- |
| Merged, one endpoint per variant | One copy per variant | One pool per variant | Another full model and its own pool |
| Unmerged, registered at startup | Shared | Shared | One adapter |
| Unmerged, resolved at request time | Shared | Shared | One adapter, plus a slow first request |
| Hosted per tenant | Provider's | Provider's | An entry in someone else's catalogue |

Merging is still right when variants need different base models, different GPUs,
or complete isolation. When every adapter comes from the same base, separate
copies mostly duplicate memory and workers.

## Architecture

```mermaid
flowchart TD
    subgraph train["1. Train, on a GPU pod"]
        DATA["generate_data.py<br/>extract / sql / route"] --> SFT["train_adapters.py<br/>TRL + PEFT, base weights frozen"]
        SFT --> AD["three adapters<br/>tens of MB each"]
        AD --> HUB["adapter repos on the Hub"]
    end

    subgraph deploy["2. Deploy, two layouts, identical settings"]
        HUB --> SH["shared endpoint<br/>base model + all adapters"]
        HUB --> SEP["one endpoint per adapter<br/>base model + one adapter"]
    end

    subgraph measure["3. Measure the same traffic against both"]
        SH --> BENCH["check_adapters.py<br/>latency.py<br/>cold_start.py<br/>load_test.py"]
        SEP --> BENCH
        BENCH --> OUT["delay vs execution,<br/>worker count, billed seconds"]
    end

    subgraph local["Local, no GPU required"]
        MEM["layouts/memory.py<br/>merged vs shared footprint"] --> CLI["cli.py"]
        WRK["layouts/workers.py<br/>cold start, idle timeout, queueing"] --> SIM["layouts/simulate.py<br/>shared vs separate"]
        SIM --> CLI
        ECON["layouts/economics.py<br/>GPU-hour cost"] --> CLI
    end

    OUT -.validates.-> SIM
```

## Code map

| File | Responsibility |
| --- | --- |
| `cli.py` | Local entry point. `memory`, `techniques`, `simulate`, `cost`. Talks to no GPU and no cloud account. |
| `layouts/memory.py` | The footprint arithmetic: merged versus shared base, KV-cache headroom, how many variants fit on a card, and what one more variant costs. |
| `layouts/techniques.py` | The four layouts as data, with the operational consequence of each: does it share a base model, does it share a worker pool, does the first request pay a penalty. |
| `layouts/workers.py` | The serverless pool. Workers boot, serve, idle out and get billed; every request is scored on two clocks, waiting and executing. This is where latency and cost actually come from. |
| `layouts/simulate.py` | Builds the two layouts from one identical config, drives both with one identical request stream (`steady` or `bursty`), and renders the comparison. |
| `layouts/economics.py` | GPU-hour costing, the warm-floor bill per layout, and what share of spend went to waking workers up. |
| `train/generate_data.py` | Three small datasets whose output shapes differ on purpose (JSON, a SQL query, a queue name), so at serving time it is obvious which adapter answered. |
| `train/train_adapters.py` | LoRA fine-tuning with TRL and PEFT against one shared base, plus a size check that catches an accidentally merged model. |
| `deploy/deploy.sh` | Creates either layout with identical GPU, worker limits and idle timeout, so only the layout differs. |
| `deploy/check_adapters.py` | Confirms an endpoint registered its adapters. Run before measuring anything, or you benchmark the base model by mistake. |
| `bench/latency.py` | Warm latency per adapter: does switching adapters on a shared base cost anything visible? |
| `bench/cold_start.py` | Separates `delayTime` from `executionTime` so startup cost stops hiding inside end-to-end latency. |
| `bench/load_test.py` | Drives both layouts with the same five-minute stream and records per-job waiting time and completion counts. |
| `tests/test_memory.py` | The footprint and cost arithmetic, including the cases that should fail loudly. |
| `tests/test_simulate.py` | Worker-pool behaviour: warm pools add no delay, ceilings hold, requests are never lost, and separate endpoints pay startup once per variant. |

How it fits together: `layouts/workers.py` is the engine, and everything else is
either an input to it (`simulate.py` builds layouts and traffic) or a reading off
it (`economics.py` prices the billed seconds, `cli.py` prints them). The
`train/`, `deploy/` and `bench/` directories are the real-hardware counterpart
and share no code with the simulation on purpose, so the simulation cannot
quietly assume something the deployment does not do.

## Running the local study

```bash
python cli.py memory --variants 100
python cli.py techniques --variants 100 --concurrency 4
python cli.py simulate --pattern steady
python cli.py simulate --pattern bursty
python cli.py cost --rate 0.69
```

Nothing needs installing for those. For the tests:

```bash
pip install -r requirements.txt
pytest -q
```

The `bursty` pattern is the interesting one. Under steady traffic both layouts
pay their startup cost once and look similar. Under bursts separated by gaps
longer than the idle timeout, the pools scale to zero in between, and startup is
paid **once per endpoint** every time traffic returns.

## Running it on real GPUs

Costs real money. Read `deploy/deploy.sh` before running it.

```bash
export RUNPOD_API_KEY=...        # creates and manages resources
export HF_TOKEN=...              # write access, for uploading adapters
export HF_USER=your-username
export VLLM_HUB_ID=...           # the vLLM worker listing from the Hub
```

1. **Train** on a pod with one mid-range GPU. A 1.5B model keeps this cheap; the
   shared-base mechanism is identical at 7B.
   ```bash
   python train/generate_data.py --out data --rows 600
   python train/train_adapters.py --data data --out adapters
   ```
   Each output directory should hold `adapter_config.json` and
   `adapter_model.safetensors`, the latter a few tens of megabytes. If it is
   multiple gigabytes, the adapter was merged and the experiment is already over.
   Upload the adapters, then stop the pod. The working volume survives a stopped
   pod but is deleted when the pod is terminated.

2. **Deploy** both layouts and verify them:
   ```bash
   bash deploy/deploy.sh shared
   bash deploy/deploy.sh separate
   python deploy/check_adapters.py --endpoint <ID> --expect extract sql route
   ```
   If the model list comes back with only the base model, stop. The endpoint did
   not load the adapters and every later measurement would test the wrong thing.

3. **Measure**:
   ```bash
   python bench/latency.py    --endpoint <SHARED_ID>
   python bench/cold_start.py --endpoint <SHARED_ID> --trials 3 --settle 60
   python bench/load_test.py  --shared <SHARED_ID> --separate <E_ID> <S_ID> <R_ID>
   ```

## Reading the results honestly

Three traps are worth naming, because each one produces a confident wrong
conclusion:

**Cold start is configuration, not physics.** With nothing cached, every cold
start pulls the worker image and downloads the base model and all adapters before
the engine warms up, which can put minutes in front of a model that generates in
half a second. Baking weights into the image or caching them on a network volume
removes most of it. Treat any cold-start number you measure as an unoptimised
baseline for *your current configuration*, not a property of the platform.

**A throttled worker is not a cold start.** If the platform reports throttling,
the request was waiting for GPU capacity, so its waiting time no longer measures
worker startup. Discard that trial.

**Cheaper can mean worse.** A layout that billed fewer worker-seconds over a
short run may simply have completed fewer requests and made the rest wait
minutes. Always read billed time next to the completion count, and record waiting
time and execution time separately rather than reporting one end-to-end number.

## Upstream projects this is built on

- [vLLM](https://github.com/vllm-project/vllm), whose multi-LoRA support is what
  lets one base model serve many adapters
- [PEFT](https://github.com/huggingface/peft) for LoRA adapters and
  [TRL](https://github.com/huggingface/trl) for supervised fine-tuning
- [S-LoRA](https://github.com/S-LoRA/S-LoRA), the research on serving thousands
  of concurrent adapters against one base model
