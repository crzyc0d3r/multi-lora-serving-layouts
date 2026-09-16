"""Local, GPU-free entry point for the memory maths and the layout experiment.

    python cli.py memory --variants 100
    python cli.py techniques
    python cli.py simulate --pattern bursty
    python cli.py cost --rate 0.69

Nothing here talks to a GPU or a cloud account. The scripts under ``train/``,
``deploy/`` and ``bench/`` are the ones that do.
"""

from __future__ import annotations

import argparse
from typing import List

from layouts.economics import GpuRate, always_on_monthly, startup_share
from layouts.memory import ModelSpec, comparison_rows, marginal_cost_gb, variants_per_gpu
from layouts.simulate import DEFAULT_ADAPTERS, EndpointConfig, compare, format_results
from layouts.techniques import ALL_TECHNIQUES, workers_needed


def build_spec(args: argparse.Namespace) -> ModelSpec:
    return ModelSpec(base_gb=args.base_gb, adapter_mb=args.adapter_mb, gpu_gb=args.gpu_gb)


def build_config(args: argparse.Namespace) -> EndpointConfig:
    return EndpointConfig(
        cold_start_seconds=args.cold_start,
        execution_seconds=args.execution,
        idle_seconds=args.idle,
        max_workers=args.max_workers,
    )


def cmd_memory(args: argparse.Namespace) -> None:
    spec = build_spec(args)
    print(f"base model {spec.base_gb:.1f} GB, adapter {spec.adapter_mb:.0f} MB, "
          f"GPU {spec.gpu_gb:.0f} GB")
    print()
    print(f"{'variants':>8}  {'merged':>12}  {'shared base':>12}  {'KV headroom':>12}")
    print(f"{'-' * 8}  {'-' * 12}  {'-' * 12}  {'-' * 12}")
    counts = sorted({1, 3, 10, 50, max(1, args.variants)})
    for variants, merged, shared, headroom in comparison_rows(spec, counts=counts):
        headroom_text = f"{headroom:>9.1f} GB" if headroom >= 0 else "  does not fit"
        print(f"{variants:>8}  {merged:>9.1f} GB  {shared:>9.1f} GB  {headroom_text}")
    print()
    print(f"adding one more variant costs "
          f"{marginal_cost_gb(spec, merged=True):.2f} GB merged, "
          f"{marginal_cost_gb(spec):.3f} GB with a shared base")
    print(f"variants that fit on one card, keeping 20 GB for KV cache: "
          f"{variants_per_gpu(spec, reserve_gb=20.0, merged=True)} merged, "
          f"{variants_per_gpu(spec, reserve_gb=20.0)} with a shared base")


def cmd_techniques(args: argparse.Namespace) -> None:
    for technique in ALL_TECHNIQUES:
        print(technique.title)
        print(f"  shares a base model : {'yes' if technique.shares_base_model else 'no'}")
        print(f"  shared worker pool  : {'yes' if technique.worker_pool_is_shared else 'no'}")
        print(f"  slow first request  : {'yes' if technique.first_request_penalty else 'no'}")
        print(f"  adding a variant    : {technique.marginal_unit()}")
        print(f"  good when           : {technique.good_when}")
        print(f"  watch out for       : {technique.watch_out_for}")
        print()
    print(f"warm workers to answer {args.variants} variants at {args.concurrency} "
          f"concurrent requests:")
    for technique in ALL_TECHNIQUES:
        if not technique.self_hosted:
            continue
        count = workers_needed(technique, args.variants, args.concurrency)
        print(f"  {technique.title:<40} {count}")


def cmd_simulate(args: argparse.Namespace) -> None:
    config = build_config(args)
    adapters = tuple(args.adapters)
    results = compare(pattern=args.pattern, adapters=adapters, config=config,
                      duration_seconds=args.duration, interval_seconds=args.interval)
    total = len(results[0].completions)
    print(f"pattern={args.pattern}  adapters={len(adapters)}  "
          f"cold start={config.cold_start_seconds:.0f}s  "
          f"execution={config.execution_seconds:.1f}s  "
          f"idle timeout={config.idle_seconds:.0f}s  "
          f"max workers per endpoint={config.max_workers}")
    print()
    print(format_results(results, total))
    print()
    rate = GpuRate(usd_per_hour=args.rate)
    for result in results:
        share = startup_share(result.billed_seconds, result.cold_starts,
                              config.cold_start_seconds)
        print(f"{result.layout:<20} waiting is {result.delay_share * 100:5.1f}% of total time, "
              f"startup is {share * 100:5.1f}% of the bill, "
              f"run cost {rate.cost(result.billed_seconds):.3f} USD")
    print()
    print("Run cost here covers only this short window. A layout can look cheap "
          "simply because it completed fewer requests and made the rest wait.")


def cmd_cost(args: argparse.Namespace) -> None:
    rate = GpuRate(usd_per_hour=args.rate)
    print(f"rate {rate.usd_per_hour:.3f} USD per worker-hour ({rate.label})")
    print()
    print("cost of a warm floor so every variant answers immediately:")
    for endpoints in (1, 3, 10, 100):
        monthly = always_on_monthly(rate, endpoints)
        label = "shared endpoint" if endpoints == 1 else f"{endpoints} separate endpoints"
        print(f"  {label:<24} {monthly:>10.2f} USD per month")
    print()
    print("One shared endpoint needs one warm floor. Separate endpoints need one "
          "each, which is the same duplication the memory table shows, billed by "
          "the hour instead of by the gigabyte.")


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-gb", type=float, default=15.2)
    parser.add_argument("--adapter-mb", type=float, default=40.0)
    parser.add_argument("--gpu-gb", type=float, default=80.0)
    parser.add_argument("--rate", type=float, default=0.69,
                        help="USD per worker-hour; use your own current rate")

    sub = parser.add_subparsers(dest="command")

    memory = sub.add_parser("memory", help="merged against shared-base memory")
    memory.add_argument("--variants", type=int, default=100)

    techniques = sub.add_parser("techniques", help="the four layouts side by side")
    techniques.add_argument("--variants", type=int, default=3)
    techniques.add_argument("--concurrency", type=int, default=3)

    simulate = sub.add_parser("simulate", help="one shared endpoint against one per variant")
    simulate.add_argument("--pattern", choices=("steady", "bursty"), default="steady")
    simulate.add_argument("--adapters", nargs="+", default=list(DEFAULT_ADAPTERS))
    simulate.add_argument("--duration", type=float, default=300.0)
    simulate.add_argument("--interval", type=float, default=1.0)
    simulate.add_argument("--cold-start", type=float, default=245.0)
    simulate.add_argument("--execution", type=float, default=0.5)
    simulate.add_argument("--idle", type=float, default=5.0)
    simulate.add_argument("--max-workers", type=int, default=3)

    sub.add_parser("cost", help="warm-floor cost per layout")

    args = parser.parse_args(argv)
    if args.command in (None, "memory"):
        if not hasattr(args, "variants"):
            args.variants = 100
        cmd_memory(args)
    elif args.command == "techniques":
        cmd_techniques(args)
    elif args.command == "simulate":
        cmd_simulate(args)
    elif args.command == "cost":
        cmd_cost(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
