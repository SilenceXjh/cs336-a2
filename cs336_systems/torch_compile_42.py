from __future__ import annotations

import argparse
from argparse import Namespace
from pathlib import Path
from typing import Any

import torch

from cs336_systems.benchmark import MODEL_SIZES, BenchmarkResult, benchmark, result_to_dict as model_result_to_dict
from cs336_systems.experiment_utils import cleanup_cuda, dtype_from_name, initialize_cuda_context, resolve_device, set_torch_seed, write_csv, write_json
from cs336_systems.pytorch_attention_41 import (
    AttentionBenchmarkResult,
    benchmark_one as benchmark_attention_one,
    flatten_result_for_csv as flatten_attention_result_for_csv,
    result_to_dict as attention_result_to_dict,
)


DEFAULT_OUTPUT_DIR = Path("results/torch_compile_42")
DEFAULT_ATTENTION_D_MODELS = [16, 32, 64, 128]
DEFAULT_ATTENTION_SEQUENCE_LENGTHS = [256, 1024, 4096, 8192, 16384]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS336 Assignment 2 Section 4.2 torch.compile benchmark sweep.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--attention-batch-size", type=int, default=8)
    parser.add_argument("--attention-d-models", nargs="+", type=int, default=DEFAULT_ATTENTION_D_MODELS)
    parser.add_argument("--attention-sequence-lengths", nargs="+", type=int, default=DEFAULT_ATTENTION_SEQUENCE_LENGTHS)
    parser.add_argument("--attention-warmup-steps", type=int, default=10)
    parser.add_argument("--attention-measurement-steps", type=int, default=100)

    parser.add_argument("--model-sizes", nargs="+", default=["small"], choices=["10B", "large", "medium", "small", "xl"])
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--model-warmup-steps", type=int, default=5)
    parser.add_argument("--model-measurement-steps", type=int, default=10)
    parser.add_argument("--optimizer", choices=["basics-adamw", "torch-adamw"], default="basics-adamw")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--autocast", action="store_true")
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--rope-theta", type=float, default=10_000.0)

    parser.add_argument("--skip-attention", action="store_true")
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--stop-on-oom", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Run tiny CPU/CUDA-safe configs for script validation.")
    return parser.parse_args()


def apply_smoke_test_defaults(args: argparse.Namespace) -> None:
    if not args.smoke_test:
        return
    args.attention_batch_size = 2
    args.attention_d_models = [16]
    args.attention_sequence_lengths = [32]
    args.attention_warmup_steps = 1
    args.attention_measurement_steps = 1
    args.model_sizes = ["small"]
    args.vocab_size = 100
    args.batch_size = 1
    args.context_length = 16
    args.model_warmup_steps = 1
    args.model_measurement_steps = 1


def failed_attention_result(
    *,
    implementation: str,
    args: argparse.Namespace,
    d_model: int,
    sequence_length: int,
    dtype: torch.dtype,
    device: torch.device,
    exc: BaseException,
) -> AttentionBenchmarkResult:
    from cs336_systems.pytorch_attention_41 import failed_result

    return failed_result(
        implementation=implementation,  # type: ignore[arg-type]
        batch_size=args.attention_batch_size,
        sequence_length=sequence_length,
        d_model=d_model,
        dtype=dtype,
        dtype_name=args.dtype,
        device=device,
        warmup_steps=args.attention_warmup_steps,
        measurement_steps=args.attention_measurement_steps,
        exc=exc,
    )


def run_attention_sweep(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> list[AttentionBenchmarkResult]:
    results: list[AttentionBenchmarkResult] = []
    for implementation in ("eager", "compiled"):
        for d_model in args.attention_d_models:
            for sequence_length in args.attention_sequence_lengths:
                try:
                    result = benchmark_attention_one(
                        implementation=implementation,  # type: ignore[arg-type]
                        batch_size=args.attention_batch_size,
                        sequence_length=sequence_length,
                        d_model=d_model,
                        dtype=dtype,
                        dtype_name=args.dtype,
                        device=device,
                        warmup_steps=args.attention_warmup_steps,
                        measurement_steps=args.attention_measurement_steps,
                    )
                except torch.cuda.OutOfMemoryError as exc:
                    result = failed_attention_result(
                        implementation=implementation,
                        args=args,
                        d_model=d_model,
                        sequence_length=sequence_length,
                        dtype=dtype,
                        device=device,
                        exc=exc,
                    )
                    cleanup_cuda(device)
                    results.append(result)
                    if args.stop_on_oom:
                        return results
                    continue
                except RuntimeError as exc:
                    result = failed_attention_result(
                        implementation=implementation,
                        args=args,
                        d_model=d_model,
                        sequence_length=sequence_length,
                        dtype=dtype,
                        device=device,
                        exc=exc,
                    )
                    cleanup_cuda(device)
                results.append(result)
    return results


def make_model_args(args: argparse.Namespace, *, model_size: str, compile_model: bool, mode: str) -> Namespace:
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
        mode=mode,
        warmup_steps=args.model_warmup_steps,
        measurement_steps=args.model_measurement_steps,
        device=args.device,
        dtype=args.dtype,
        autocast=args.autocast,
        optimizer=args.optimizer,
        learning_rate=args.learning_rate,
        seed=args.seed,
        compile=compile_model,
        profile_nvtx=False,
        nvtx_capture_name="profile_region",
        annotate_attention=False,
        cuda_profiler_capture=False,
        output_json=None,
        output_csv=None,
    )


def run_model_sweep(args: argparse.Namespace) -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []
    for model_size in args.model_sizes:
        for compile_model in (False, True):
            for mode in ("forward", "train"):
                result = benchmark(make_model_args(args, model_size=model_size, compile_model=compile_model, mode=mode))
                results.append(result)
                cleanup_cuda(args.device)
    return results


def mean_ms(summary: Any) -> str:
    return f"{summary.mean_s * 1000:.3f}"


def attention_markdown_table(results: list[AttentionBenchmarkResult]) -> str:
    headers = ["d_model", "seq_len", "eager fwd ms", "compiled fwd ms", "eager bwd ms", "compiled bwd ms", "compiled/eager fwd", "compiled/eager bwd", "status"]
    by_config: dict[tuple[int, int], dict[str, AttentionBenchmarkResult]] = {}
    for result in results:
        by_config.setdefault((result.d_model, result.sequence_length), {})[result.implementation] = result

    rows: list[list[str]] = []
    for d_model, sequence_length in sorted(by_config):
        eager = by_config[(d_model, sequence_length)].get("eager")
        compiled = by_config[(d_model, sequence_length)].get("compiled")
        eager_ok = eager is not None and eager.status == "ok"
        compiled_ok = compiled is not None and compiled.status == "ok"
        if eager_ok and compiled_ok:
            fwd_ratio = compiled.forward.mean_s / eager.forward.mean_s if eager.forward.mean_s else 0.0
            bwd_ratio = compiled.backward.mean_s / eager.backward.mean_s if eager.backward.mean_s else 0.0
            rows.append(
                [
                    str(d_model),
                    str(sequence_length),
                    mean_ms(eager.forward),
                    mean_ms(compiled.forward),
                    mean_ms(eager.backward),
                    mean_ms(compiled.backward),
                    f"{fwd_ratio:.2f}x",
                    f"{bwd_ratio:.2f}x",
                    "ok",
                ]
            )
        else:
            statuses = []
            if eager is not None:
                statuses.append(f"eager={eager.status}")
            if compiled is not None:
                statuses.append(f"compiled={compiled.status}")
            rows.append([str(d_model), str(sequence_length), "", "", "", "", "", "", ", ".join(statuses)])
    return markdown_table(headers, rows)


def model_markdown_table(results: list[BenchmarkResult]) -> str:
    headers = ["model", "mode", "compile", "total ms", "forward ms", "loss ms", "backward ms", "optimizer ms"]
    rows: list[list[str]] = []
    for result in results:
        rows.append(
            [
                infer_model_size(result),
                result.mode,
                str(result.compile),
                mean_ms(result.timings["total"]),
                mean_ms(result.timings["forward"]),
                mean_ms(result.timings["loss"]) if "loss" in result.timings else "",
                mean_ms(result.timings["backward"]) if "backward" in result.timings else "",
                mean_ms(result.timings["optimizer"]) if "optimizer" in result.timings else "",
            ]
        )
    return markdown_table(headers, rows)


def infer_model_size(result: BenchmarkResult) -> str:
    result_config = {
        "d_model": result.d_model,
        "d_ff": result.d_ff,
        "num_layers": result.num_layers,
        "num_heads": result.num_heads,
    }
    for name, config in MODEL_SIZES.items():
        if config == result_config:
            return name
    return "custom"


def writeup_snippets(attention_results: list[AttentionBenchmarkResult], model_results: list[BenchmarkResult]) -> str:
    lines: list[str] = ["# Torch Compile writeup snippets", ""]
    if attention_results:
        ratios = []
        by_config: dict[tuple[int, int], dict[str, AttentionBenchmarkResult]] = {}
        for result in attention_results:
            by_config.setdefault((result.d_model, result.sequence_length), {})[result.implementation] = result
        for pair in by_config.values():
            eager = pair.get("eager")
            compiled = pair.get("compiled")
            if eager is not None and compiled is not None and eager.status == "ok" and compiled.status == "ok":
                ratios.append((compiled.forward.mean_s / eager.forward.mean_s, compiled.backward.mean_s / eager.backward.mean_s))
        if ratios:
            avg_fwd = sum(ratio[0] for ratio in ratios) / len(ratios)
            avg_bwd = sum(ratio[1] for ratio in ratios) / len(ratios)
            lines.extend(
                [
                    "## 4.2(a)",
                    f"Across the successful attention configurations, torch.compile changed the forward pass to {avg_fwd:.2f}x of eager time on average and the backward pass to {avg_bwd:.2f}x of eager time on average. See attention_compile_table.md for per-shape timings.",
                    "",
                ]
            )
    if model_results:
        by_config: dict[tuple[str, str], dict[bool, BenchmarkResult]] = {}
        for result in model_results:
            by_config.setdefault((infer_model_size(result), result.mode), {})[result.compile] = result
        comparisons: list[str] = []
        for (model_size, mode), pair in sorted(by_config.items()):
            eager = pair.get(False)
            compiled = pair.get(True)
            if eager is not None and compiled is not None:
                total_ratio = compiled.timings["total"].mean_s / eager.timings["total"].mean_s
                forward_ratio = compiled.timings["forward"].mean_s / eager.timings["forward"].mean_s
                comparisons.append(f"{model_size} {mode}: total {total_ratio:.2f}x, forward {forward_ratio:.2f}x")
        if comparisons:
            lines.extend(
                [
                    "## 4.2(b)",
                    "For the compiled Transformer model, the compiled/eager ratios were: " + "; ".join(comparisons) + ". See model_compile_table.md for the full timing breakdown.",
                    "",
                ]
            )
    return "\n".join(lines)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    lines = [
        "| " + " | ".join(headers[index].ljust(widths[index]) for index in range(len(headers))) + " |",
        "| " + " | ".join("-" * widths[index] for index in range(len(headers))) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(headers))) + " |")
    return "\n".join(lines) + "\n"


def jsonable_settings(args: argparse.Namespace) -> dict[str, Any]:
    settings: dict[str, Any] = {}
    for key, value in vars(args).items():
        settings[key] = str(value) if isinstance(value, Path) else value
    return settings


def write_outputs(output_dir: Path, attention_results: list[AttentionBenchmarkResult], model_results: list[BenchmarkResult], args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in (
        "torch_compile_results.json",
        "attention_results.csv",
        "model_results.csv",
        "attention_compile_table.md",
        "model_compile_table.md",
        "writeup_snippets.md",
    ):
        path = output_dir / filename
        if path.exists():
            path.unlink()

    write_json(
        output_dir / "torch_compile_results.json",
        {
            "experiment": "assignment2_section_4_2_torch_compile",
            "settings": jsonable_settings(args),
            "attention_results": [attention_result_to_dict(result) for result in attention_results],
            "model_results": [model_result_to_dict(result) for result in model_results],
        },
    )
    write_csv(output_dir / "attention_results.csv", [flatten_attention_result_for_csv(result) for result in attention_results])
    model_rows: list[dict[str, Any]] = []
    for result in model_results:
        base = model_result_to_dict(result)
        timings = base.pop("timings")
        model_rows.extend({**base, "component": component, **summary} for component, summary in timings.items())
    write_csv(output_dir / "model_results.csv", model_rows)

    if attention_results:
        (output_dir / "attention_compile_table.md").write_text(attention_markdown_table(attention_results))
    if model_results:
        (output_dir / "model_compile_table.md").write_text(model_markdown_table(model_results))
    (output_dir / "writeup_snippets.md").write_text(writeup_snippets(attention_results, model_results))


def main() -> None:
    args = parse_args()
    apply_smoke_test_defaults(args)
    device = resolve_device(args.device)
    dtype = dtype_from_name(args.dtype)
    initialize_cuda_context(device)
    set_torch_seed(args.seed, device)

    attention_results: list[AttentionBenchmarkResult] = []
    model_results: list[BenchmarkResult] = []
    if not args.skip_attention:
        attention_results = run_attention_sweep(args, device, dtype)
    if not args.skip_model:
        model_results = run_model_sweep(args)

    write_outputs(args.output_dir, attention_results, model_results, args)
    print(f"Wrote Section 4.2 results to {args.output_dir}")


if __name__ == "__main__":
    main()
