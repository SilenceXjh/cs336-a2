from __future__ import annotations

import argparse
import os
from argparse import Namespace
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cs336-matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402

from cs336_systems.benchmark import MODEL_SIZES, BenchmarkResult, benchmark, print_result, result_to_dict  # noqa: E402
from cs336_systems.experiment_utils import cleanup_cuda, write_csv, write_json  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


TABLE_1_MODEL_ORDER = ["small", "medium", "large", "xl", "10B"]
PLOTTED_COMPONENTS = ["forward", "backward", "optimizer"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the CS336 Assignment 2 Section 2.1.3(b) benchmark sweep and plot the results.")
    parser.add_argument("--model-sizes", nargs="+", choices=TABLE_1_MODEL_ORDER, default=TABLE_1_MODEL_ORDER, help="Model sizes from Table 1 to benchmark.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/benchmark_213b"))
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measurement-steps", type=int, default=10)
    parser.add_argument("--device", default="cuda", help="Device to benchmark on. Defaults to cuda.")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--autocast", action="store_true")
    parser.add_argument("--optimizer", choices=["basics-adamw", "torch-adamw"], default="basics-adamw")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--linear-y", action="store_true", help="Use a linear y-axis instead of the default log scale.")
    return parser.parse_args()


def make_benchmark_args(args: argparse.Namespace, model_size: str) -> Namespace:
    return Namespace(
        model_size=model_size,
        vocab_size=args.vocab_size,
        batch_size=args.batch_size,
        context_length=args.context_length,
        d_model=None,
        d_ff=None,
        num_layers=None,
        num_heads=None,
        rope_theta=args.rope_theta,
        no_rope=args.no_rope,
        mode="train",
        warmup_steps=args.warmup_steps,
        measurement_steps=args.measurement_steps,
        device=args.device,
        dtype=args.dtype,
        autocast=args.autocast,
        optimizer=args.optimizer,
        learning_rate=args.learning_rate,
        seed=args.seed,
        compile=args.compile,
        output_json=None,
        output_csv=None,
    )


def write_results_json(path: Path, results: list[BenchmarkResult], args: argparse.Namespace) -> None:
    payload: dict[str, Any] = {
        "experiment": "assignment2_section_2_1_3_b",
        "settings": {
            "model_sizes": args.model_sizes,
            "vocab_size": args.vocab_size,
            "batch_size": args.batch_size,
            "context_length": args.context_length,
            "warmup_steps": args.warmup_steps,
            "measurement_steps": args.measurement_steps,
            "device": args.device,
            "dtype": args.dtype,
            "autocast": args.autocast,
            "optimizer": args.optimizer,
            "compile": args.compile,
        },
        "results": [result_to_dict(result) for result in results],
    }
    write_json(path, payload)


def write_component_csv(path: Path, results: list[BenchmarkResult]) -> None:
    rows: list[dict[str, Any]] = []
    for result in results:
        model_size = infer_model_size(result)
        for component, summary in result.timings.items():
            rows.append(
                {
                    "model_size": model_size,
                    "component": component,
                    "mean_ms": summary.mean_s * 1000,
                    "std_ms": summary.std_s * 1000,
                    "min_ms": summary.min_s * 1000,
                    "max_ms": summary.max_s * 1000,
                    "parameter_count": result.parameter_count,
                    "batch_size": result.batch_size,
                    "context_length": result.context_length,
                    "vocab_size": result.vocab_size,
                    "d_model": result.d_model,
                    "d_ff": result.d_ff,
                    "num_layers": result.num_layers,
                    "num_heads": result.num_heads,
                    "device": result.device,
                    "dtype": result.dtype,
                    "autocast": result.autocast,
                    "warmup_steps": result.warmup_steps,
                    "measurement_steps": result.measurement_steps,
                }
            )
    write_csv(path, rows)


def write_writeup_table(path: Path, results: list[BenchmarkResult]) -> None:
    headers = ["model", "forward mean+-std (ms)", "backward mean+-std (ms)", "optimizer mean+-std (ms)"]
    rows = []
    for result in results:
        row = [infer_model_size(result)]
        for component in PLOTTED_COMPONENTS:
            summary = result.timings[component]
            row.append(f"{summary.mean_s * 1000:.2f} +- {summary.std_s * 1000:.2f}")
        rows.append(row)

    widths = [max([len(headers[i]), *(len(row[i]) for row in rows)]) for i in range(len(headers))]
    lines = [
        "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    path.write_text("\n".join(lines) + "\n")


def infer_model_size(result: BenchmarkResult) -> str:
    result_config = {
        "d_model": result.d_model,
        "d_ff": result.d_ff,
        "num_layers": result.num_layers,
        "num_heads": result.num_heads,
    }
    for name in TABLE_1_MODEL_ORDER:
        if MODEL_SIZES[name] == result_config:
            return name
    return "custom"


def plot_component_bars(path: Path, results: list[BenchmarkResult], *, linear_y: bool) -> None:
    if not results:
        return

    model_labels = [infer_model_size(result) for result in results]
    x_positions = list(range(len(results)))
    bar_width = 0.24
    offsets = {
        "forward": -bar_width,
        "backward": 0.0,
        "optimizer": bar_width,
    }
    colors = {
        "forward": "#4C78A8",
        "backward": "#F58518",
        "optimizer": "#54A24B",
    }

    fig, ax = plt.subplots(figsize=(11, 6))
    for component in PLOTTED_COMPONENTS:
        means_ms = [result.timings[component].mean_s * 1000 for result in results]
        stds_ms = [result.timings[component].std_s * 1000 for result in results]
        xs = [x + offsets[component] for x in x_positions]
        ax.bar(xs, means_ms, width=bar_width, yerr=stds_ms, capsize=4, label=component, color=colors[component], alpha=0.9)

    ax.set_title("CS336 Assignment 2 Section 2.1.3(b): Transformer Step Timing")
    ax.set_xlabel("Model size")
    ax.set_ylabel("Time per step component (ms)")
    ax.set_xticks(x_positions, model_labels)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="Component")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_total_stack(path: Path, results: list[BenchmarkResult], *, linear_y: bool) -> None:
    if not results:
        return

    model_labels = [infer_model_size(result) for result in results]
    fig, ax = plt.subplots(figsize=(11, 6))
    bottoms = [0.0 for _ in results]
    colors = {
        "forward": "#4C78A8",
        "loss": "#B279A2",
        "backward": "#F58518",
        "optimizer": "#54A24B",
        "other": "#BAB0AC",
    }

    component_values = {
        component: [result.timings[component].mean_s * 1000 if component in result.timings else 0.0 for result in results]
        for component in ["forward", "loss", "backward", "optimizer"]
    }
    measured_totals = [
        sum(component_values[component][i] for component in component_values)
        for i in range(len(results))
    ]
    total_values = [result.timings["total"].mean_s * 1000 for result in results]
    component_values["other"] = [
        max(total - measured, 0.0)
        for total, measured in zip(total_values, measured_totals, strict=True)
    ]

    for component in ["forward", "loss", "backward", "optimizer", "other"]:
        values = component_values[component]
        ax.bar(model_labels, values, bottom=bottoms, label=component, color=colors[component], alpha=0.9)
        bottoms = [bottom + value for bottom, value in zip(bottoms, values, strict=True)]

    ax.set_title("CS336 Assignment 2 Section 2.1.3(b): Full Training Step Breakdown")
    ax.set_xlabel("Model size")
    ax.set_ylabel("Mean time per training step (ms)")
    if not linear_y:
        ax.text(
            0.01,
            0.98,
            "Stacked breakdown uses a linear y-axis; use component_timings.png for log-scale comparisons.",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            color="#555555",
        )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="Component")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_outputs(args: argparse.Namespace, results: list[BenchmarkResult]) -> None:
    write_results_json(args.output_dir / "results.json", results, args)
    write_component_csv(args.output_dir / "component_timings.csv", results)
    write_writeup_table(args.output_dir / "writeup_table.md", results)
    plot_component_bars(args.output_dir / "component_timings.png", results, linear_y=args.linear_y)
    plot_total_stack(args.output_dir / "training_step_breakdown.png", results, linear_y=args.linear_y)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results: list[BenchmarkResult] = []
    try:
        for model_size in args.model_sizes:
            print(f"\n=== Benchmarking {model_size} ===")
            try:
                result = benchmark(make_benchmark_args(args, model_size))
                print_result(result)
                results.append(result)
            finally:
                cleanup_cuda(args.device)
    except Exception:
        if results:
            write_outputs(args, results)
            print(f"\nBenchmark failed; wrote partial results to {args.output_dir}")
        raise

    write_outputs(args, results)

    print(f"\nWrote results to {args.output_dir}")


if __name__ == "__main__":
    main()
