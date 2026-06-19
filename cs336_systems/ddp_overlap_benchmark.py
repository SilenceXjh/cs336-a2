from __future__ import annotations

import argparse
import json
from copy import copy
from pathlib import Path
from typing import Any

from cs336_systems.experiment_utils import MODEL_SIZES, write_csv
from cs336_systems.naive_ddp_benchmark import run_naive_ddp_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare synchronous per-parameter DDP against overlapped per-parameter DDP.")
    parser.add_argument("--world-size", type=int, default=2, help="Number of DDP ranks. The assignment setting is 2.")
    parser.add_argument("--backend", choices=["auto", "gloo", "nccl"], default="auto")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=None, help="Base port. The script uses a fresh port for each mode when omitted.")
    parser.add_argument("--model-sizes", nargs="+", choices=sorted(MODEL_SIZES), default=["medium", "large"], help="Model sizes to compare.")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--global-batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=None, help="Override named model d_model.")
    parser.add_argument("--d-ff", type=int, default=None, help="Override named model d_ff.")
    parser.add_argument("--num-layers", type=int, default=None, help="Override named model layer count.")
    parser.add_argument("--num-heads", type=int, default=None, help="Override named model head count.")
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--autocast", action="store_true")
    parser.add_argument("--optimizer", choices=["basics-adamw", "torch-adamw"], default="basics-adamw")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measurement-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--process-group-timeout-s", type=int, default=120)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/ddp_overlap_comparison/ddp_overlap_comparison"),
        help="Output prefix for .md, .csv, and .json.",
    )
    return parser.parse_args()


def _benchmark_args(args: argparse.Namespace, *, model_size: str, gradient_sync_mode: str, run_index: int) -> argparse.Namespace:
    benchmark_args = copy(args)
    benchmark_args.model_size = model_size
    benchmark_args.gradient_sync_mode = gradient_sync_mode
    benchmark_args.output = ""
    if args.master_port is not None:
        benchmark_args.master_port = args.master_port + run_index
    return benchmark_args


def _mean_ms(result: dict[str, Any], component: str) -> float:
    return float(result["distributed_summaries"][component]["mean_s"]) * 1e3


def _comparison_row(model_size: str, individual: dict[str, Any], overlap: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "model_size": model_size,
        "individual_status": individual.get("status"),
        "overlap_status": overlap.get("status"),
    }
    if individual.get("status") != "ok" or overlap.get("status") != "ok":
        row["status"] = "failed"
        row["individual_error"] = individual.get("rank_errors", [{}])[0].get("error", "")
        row["overlap_error"] = overlap.get("rank_errors", [{}])[0].get("error", "")
        return row

    individual_total_ms = _mean_ms(individual, "total")
    overlap_total_ms = _mean_ms(overlap, "total")
    individual_backward_ms = _mean_ms(individual, "backward")
    overlap_backward_ms = _mean_ms(overlap, "backward")
    individual_communication_ms = _mean_ms(individual, "communication")
    overlap_tail_communication_ms = _mean_ms(overlap, "communication")
    row.update(
        {
            "status": "ok",
            "parameter_count": individual["parameter_count"],
            "world_size": individual["world_size"],
            "backend": individual["backend"],
            "device": individual["device"],
            "global_batch_size": individual["global_batch_size"],
            "context_length": individual["context_length"],
            "dtype": individual["dtype"],
            "autocast": individual["autocast"],
            "optimizer": individual["optimizer"],
            "individual_total_ms": individual_total_ms,
            "overlap_total_ms": overlap_total_ms,
            "total_speedup": individual_total_ms / overlap_total_ms,
            "total_delta_ms": individual_total_ms - overlap_total_ms,
            "individual_backward_ms": individual_backward_ms,
            "overlap_backward_ms": overlap_backward_ms,
            "backward_delta_ms": individual_backward_ms - overlap_backward_ms,
            "individual_communication_ms": individual_communication_ms,
            "overlap_tail_communication_ms": overlap_tail_communication_ms,
            "tail_communication_delta_ms": individual_communication_ms - overlap_tail_communication_ms,
            "individual_communication_fraction": individual["communication_fraction"],
            "overlap_tail_communication_fraction": overlap["communication_fraction"],
        }
    )
    return row


def _format_float(value: Any, digits: int = 3) -> str:
    if value == "" or value is None:
        return ""
    return f"{float(value):.{digits}f}"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _format_markdown(comparison_rows: list[dict[str, Any]]) -> str:
    lines = ["# Overlapped DDP Comparison", ""]
    ok_rows = [row for row in comparison_rows if row.get("status") == "ok"]
    if ok_rows:
        lines.extend(
            [
                "## Summary",
                "",
                "The main assignment metric is end-to-end step time. In overlap mode, the communication column is only the exposed tail after backward; communication launched during backward is accounted for in total step time.",
                "",
                _markdown_table(
                    [
                        "Model",
                        "Naive total (ms)",
                        "Overlap total (ms)",
                        "Total speedup",
                        "Total delta (ms)",
                        "Naive comm (ms)",
                        "Overlap tail comm (ms)",
                    ],
                    [
                        [
                            str(row["model_size"]),
                            _format_float(row["individual_total_ms"]),
                            _format_float(row["overlap_total_ms"]),
                            _format_float(row["total_speedup"], 2) + "x",
                            _format_float(row["total_delta_ms"]),
                            _format_float(row["individual_communication_ms"]),
                            _format_float(row["overlap_tail_communication_ms"]),
                        ]
                        for row in ok_rows
                    ],
                ),
                "",
                "## Backward And Tail Communication",
                "",
                _markdown_table(
                    [
                        "Model",
                        "Naive backward (ms)",
                        "Overlap backward (ms)",
                        "Backward delta (ms)",
                        "Naive comm fraction",
                        "Overlap tail comm fraction",
                    ],
                    [
                        [
                            str(row["model_size"]),
                            _format_float(row["individual_backward_ms"]),
                            _format_float(row["overlap_backward_ms"]),
                            _format_float(row["backward_delta_ms"]),
                            _format_float(row["individual_communication_fraction"] * 100, 2) + "%",
                            _format_float(row["overlap_tail_communication_fraction"] * 100, 2) + "%",
                        ]
                        for row in ok_rows
                    ],
                ),
                "",
            ]
        )

    failed_rows = [row for row in comparison_rows if row.get("status") != "ok"]
    if failed_rows:
        lines.extend(
            [
                "## Failed Runs",
                "",
                _markdown_table(
                    ["Model", "Naive status", "Overlap status", "Naive error", "Overlap error"],
                    [
                        [
                            str(row["model_size"]),
                            str(row.get("individual_status", "")),
                            str(row.get("overlap_status", "")),
                            str(row.get("individual_error", "")).replace("\n", " "),
                            str(row.get("overlap_error", "")).replace("\n", " "),
                        ]
                        for row in failed_rows
                    ],
                ),
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def _write_outputs(output_prefix: Path, comparison_rows: list[dict[str, Any]], raw_results: list[dict[str, Any]]) -> None:
    if output_prefix.suffix.lower() in {".md", ".markdown", ".csv", ".json"}:
        output_prefix = output_prefix.with_suffix("")
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    markdown_path = output_prefix.with_suffix(".md")
    markdown_path.write_text(_format_markdown(comparison_rows))
    write_csv(output_prefix.with_suffix(".csv"), comparison_rows, write_empty=True)
    output_prefix.with_suffix(".json").write_text(json.dumps({"comparison": comparison_rows, "raw_results": raw_results}, indent=2, sort_keys=True) + "\n")
    print(f"Wrote comparison to {markdown_path}, {output_prefix.with_suffix('.csv')}, and {output_prefix.with_suffix('.json')}", flush=True)


def run_comparison(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    comparison_rows: list[dict[str, Any]] = []
    raw_results: list[dict[str, Any]] = []
    run_index = 0
    for model_size in args.model_sizes:
        print(f"Comparing DDP gradient sync modes for model_size={model_size}", flush=True)
        individual = run_naive_ddp_benchmark(_benchmark_args(args, model_size=model_size, gradient_sync_mode="individual", run_index=run_index))
        run_index += 1
        overlap = run_naive_ddp_benchmark(_benchmark_args(args, model_size=model_size, gradient_sync_mode="overlap", run_index=run_index))
        run_index += 1
        raw_results.extend([individual, overlap])
        row = _comparison_row(model_size, individual, overlap)
        comparison_rows.append(row)
        if row.get("status") == "ok":
            print(
                f"comparison model={model_size} total_speedup={row['total_speedup']:.2f}x "
                f"total_delta={row['total_delta_ms']:.3f}ms "
                f"overlap_tail_comm={row['overlap_tail_communication_ms']:.3f}ms",
                flush=True,
            )
        else:
            print(f"comparison model={model_size} failed individual={row.get('individual_status')} overlap={row.get('overlap_status')}", flush=True)
    return comparison_rows, raw_results


def main() -> None:
    args = parse_args()
    comparison_rows, raw_results = run_comparison(args)
    if args.output:
        _write_outputs(args.output, comparison_rows, raw_results)


if __name__ == "__main__":
    main()
