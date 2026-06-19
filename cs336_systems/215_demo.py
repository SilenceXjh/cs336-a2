from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from cs336_systems import benchmark as benchmark_module
from cs336_systems.experiment_utils import cleanup_cuda, dtype_name, resolve_device as resolve_experiment_device, write_csv, write_json


DEFAULT_OUTPUT_DIR = Path("results/mixed_precision_215")


@dataclass(frozen=True)
class AccumulationResult:
    name: str
    result: float
    dtype: str
    absolute_error: float


@dataclass(frozen=True)
class ToyDtypeResult:
    device: str
    autocast_dtype: str
    parameter_inside_autocast: str
    fc1_output: str
    relu_output: str
    layer_norm_output: str
    logits: str
    loss: str
    gradient: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the experiments needed for CS336 Assignment 2 Section 2.1.5.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="auto", help='Use "auto", "cuda", or "cpu". Assignment timings should be run on CUDA.')
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measurement-steps", type=int, default=10)
    parser.add_argument("--model-sizes", nargs="+", default=["small", "medium", "large", "xl", "10B"], choices=sorted(benchmark_module.MODEL_SIZES))
    parser.add_argument("--skip-benchmark", action="store_true", help="Only run the accumulation and ToyModel dtype experiments.")
    parser.add_argument("--compile", action="store_true", help="Pass --compile through to the benchmark runs.")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    return resolve_experiment_device(name)


def run_accumulation_experiment() -> list[AccumulationResult]:
    target = 10.0
    results: list[AccumulationResult] = []

    s = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        s += torch.tensor(0.01, dtype=torch.float32)
    results.append(AccumulationResult("fp32_accumulator_fp32_input", float(s.item()), dtype_name(s.dtype), abs(float(s.item()) - target)))

    s = torch.tensor(0, dtype=torch.float16)
    for _ in range(1000):
        s += torch.tensor(0.01, dtype=torch.float16)
    results.append(AccumulationResult("fp16_accumulator_fp16_input", float(s.item()), dtype_name(s.dtype), abs(float(s.item()) - target)))

    s = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        s += torch.tensor(0.01, dtype=torch.float16)
    results.append(AccumulationResult("fp32_accumulator_fp16_input", float(s.item()), dtype_name(s.dtype), abs(float(s.item()) - target)))

    s = torch.tensor(0, dtype=torch.float32)
    for _ in range(1000):
        x = torch.tensor(0.01, dtype=torch.float16)
        s += x.type(torch.float32)
    results.append(AccumulationResult("fp32_accumulator_fp16_input_cast_to_fp32", float(s.item()), dtype_name(s.dtype), abs(float(s.item()) - target)))

    return results


class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()
        self.saved_dtypes: dict[str, str] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fc1_output = self.fc1(x)
        self.saved_dtypes["fc1_output"] = dtype_name(fc1_output.dtype)

        relu_output = self.relu(fc1_output)
        self.saved_dtypes["relu_output"] = dtype_name(relu_output.dtype)

        ln_output = self.ln(relu_output)
        self.saved_dtypes["layer_norm_output"] = dtype_name(ln_output.dtype)

        logits = self.fc2(ln_output)
        self.saved_dtypes["logits"] = dtype_name(logits.dtype)
        return logits


def run_toy_dtype_experiment(device: torch.device) -> ToyDtypeResult:
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)

    autocast_dtype = torch.float16
    model = ToyModel(in_features=16, out_features=4).to(device=device)
    x = torch.randn(8, 16, device=device)
    y = torch.randint(4, (8,), device=device)
    loss_fn = nn.CrossEntropyLoss()

    with torch.autocast(device_type=device.type, dtype=autocast_dtype):
        parameter_inside_autocast = dtype_name(model.fc1.weight.dtype)
        logits = model(x)
        loss = loss_fn(logits, y)

    loss.backward()

    return ToyDtypeResult(
        device=str(device),
        autocast_dtype=dtype_name(autocast_dtype),
        parameter_inside_autocast=parameter_inside_autocast,
        fc1_output=model.saved_dtypes["fc1_output"],
        relu_output=model.saved_dtypes["relu_output"],
        layer_norm_output=model.saved_dtypes["layer_norm_output"],
        logits=model.saved_dtypes["logits"],
        loss=dtype_name(loss.dtype),
        gradient=dtype_name(model.fc1.weight.grad.dtype),
    )


def make_benchmark_args(args: argparse.Namespace, device: torch.device, model_size: str, *, dtype: str, autocast: bool) -> SimpleNamespace:
    return SimpleNamespace(
        model_size=model_size,
        vocab_size=args.vocab_size,
        batch_size=args.batch_size,
        context_length=args.context_length,
        d_model=None,
        d_ff=None,
        num_layers=None,
        num_heads=None,
        rope_theta=10_000.0,
        no_rope=False,
        mode="forward-backward",
        warmup_steps=args.warmup_steps,
        measurement_steps=args.measurement_steps,
        device=str(device),
        dtype=dtype,
        autocast=autocast,
        optimizer="basics-adamw",
        learning_rate=1e-3,
        seed=0,
        compile=args.compile,
        profile_nvtx=False,
        nvtx_capture_name="profile_region",
        annotate_attention=False,
        cuda_profiler_capture=False,
        output_json=None,
        output_csv=None,
    )


def flatten_benchmark_result(model_size: str, precision: str, result: benchmark_module.BenchmarkResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base = benchmark_module.result_to_dict(result)
    timings = base.pop("timings")
    for component, summary in timings.items():
        rows.append(
            {
                "model_size": model_size,
                "precision": precision,
                "status": "ok",
                "error": "",
                "component": component,
                "mean_ms": summary["mean_s"] * 1000,
                "std_ms": summary["std_s"] * 1000,
                "min_ms": summary["min_s"] * 1000,
                "max_ms": summary["max_s"] * 1000,
                **base,
            }
        )
    return rows


def run_benchmarks(args: argparse.Namespace, device: torch.device) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    runs = [
        ("fp32", "float32", False),
        ("bf16_autocast", "bfloat16", True),
    ]

    for model_size in args.model_sizes:
        for precision, dtype, autocast in runs:
            print(f"benchmark model={model_size} precision={precision}", flush=True)
            try:
                bench_args = make_benchmark_args(args, device, model_size, dtype=dtype, autocast=autocast)
                result = benchmark_module.benchmark(bench_args)
                benchmark_module.print_result(result)
                rows.extend(flatten_benchmark_result(model_size, precision, result))
            except RuntimeError as exc:
                if device.type == "cuda":
                    cleanup_cuda(device)
                message = str(exc).replace("\n", " ")
                rows.append(
                    {
                        "model_size": model_size,
                        "precision": precision,
                        "status": "error",
                        "error": message,
                        "component": "",
                        "mean_ms": "",
                        "std_ms": "",
                        "min_ms": "",
                        "max_ms": "",
                        "mode": "forward-backward",
                        "device": str(device),
                        "dtype": dtype,
                        "autocast": autocast,
                        "batch_size": args.batch_size,
                        "context_length": args.context_length,
                        "vocab_size": args.vocab_size,
                        "d_model": benchmark_module.MODEL_SIZES[model_size]["d_model"],
                        "d_ff": benchmark_module.MODEL_SIZES[model_size]["d_ff"],
                        "num_layers": benchmark_module.MODEL_SIZES[model_size]["num_layers"],
                        "num_heads": benchmark_module.MODEL_SIZES[model_size]["num_heads"],
                        "warmup_steps": args.warmup_steps,
                        "measurement_steps": args.measurement_steps,
                        "parameter_count": "",
                    }
                )
                print(f"failed model={model_size} precision={precision}: {message}", flush=True)

    return rows


def format_ms(value: Any) -> str:
    if value == "" or value is None:
        return "n/a"
    return f"{float(value):.3f}"


def make_markdown_table(rows: list[dict[str, Any]]) -> str:
    indexed = {
        (row["model_size"], row["precision"], row["component"]): row
        for row in rows
        if row.get("status") == "ok" and row.get("component") in {"forward", "backward", "total"}
    }
    lines = [
        "| model | component | FP32 mean ms | BF16 autocast mean ms | speedup |",
        "|---|---:|---:|---:|---:|",
    ]
    for model_size in sorted({row["model_size"] for row in rows}, key=list(benchmark_module.MODEL_SIZES).index):
        for component in ("forward", "backward", "total"):
            fp32 = indexed.get((model_size, "fp32", component))
            bf16 = indexed.get((model_size, "bf16_autocast", component))
            if fp32 is None and bf16 is None:
                continue
            fp32_ms = fp32["mean_ms"] if fp32 else ""
            bf16_ms = bf16["mean_ms"] if bf16 else ""
            speedup = "n/a"
            if fp32 and bf16 and float(bf16_ms) > 0:
                speedup = f"{float(fp32_ms) / float(bf16_ms):.2f}x"
            lines.append(f"| {model_size} | {component} | {format_ms(fp32_ms)} | {format_ms(bf16_ms)} | {speedup} |")

    errors = [row for row in rows if row.get("status") == "error"]
    if errors:
        lines.extend(["", "Runs that failed:", "", "| model | precision | error |", "|---|---|---|"])
        for row in errors:
            lines.append(f"| {row['model_size']} | {row['precision']} | {row['error'][:200]} |")

    return "\n".join(lines) + "\n"


def make_writeup_snippets(accumulation: list[AccumulationResult], toy: ToyDtypeResult, benchmark_rows: list[dict[str, Any]]) -> str:
    accumulation_values = ", ".join(f"{row.name}={row.result:.6g} ({row.dtype})" for row in accumulation)
    lines = [
        "# Section 2.1.5 Writeup Snippets",
        "",
        "## mixed_precision_accumulation",
        "",
        f"The four accumulation results were: {accumulation_values}. FP16 accumulation has the largest error because the running sum is rounded to FP16 after every update; keeping the accumulator in FP32 substantially reduces accumulation error, although an FP16 input has already rounded 0.01 before it is added.",
        "",
        "## benchmarking_mixed_precision (a)",
        "",
        f"On device `{toy.device}` with autocast dtype `{toy.autocast_dtype}`, the observed dtypes were: parameters `{toy.parameter_inside_autocast}`, fc1 output `{toy.fc1_output}`, layer norm output `{toy.layer_norm_output}`, logits `{toy.logits}`, loss `{toy.loss}`, and gradients `{toy.gradient}`.",
        "",
        "## benchmarking_mixed_precision (b)",
        "",
        "Layer normalization is sensitive to mixed precision mainly in its reductions for the mean and variance, and in the normalization step that uses those statistics. BF16 has the same exponent range as FP32, so it is less prone to overflow/underflow than FP16, but its mantissa is still shorter; FP32 accumulation for normalization-style reductions remains the conservative choice.",
        "",
        "## benchmarking_mixed_precision (c)",
        "",
    ]
    if benchmark_rows:
        lines.append("Use `benchmark_table.md` for the timing table. In general, BF16 autocast should help more as model size grows because larger models spend a higher fraction of time in Tensor Core-friendly matrix multiplications; failed rows should be reported as OOM or runtime failures rather than omitted.")
    else:
        lines.append("Benchmarking was skipped, so no FP32/BF16 timing comparison was generated.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"writing 2.1.5 results to {args.output_dir}", flush=True)
    print(f"using device={device}", flush=True)
    if device.type != "cuda":
        print("warning: assignment benchmark timings should be collected on a CUDA GPU.", flush=True)

    accumulation = run_accumulation_experiment()
    toy = run_toy_dtype_experiment(device)
    benchmark_rows: list[dict[str, Any]] = []
    if not args.skip_benchmark:
        benchmark_rows = run_benchmarks(args, device)

    write_json(args.output_dir / "accumulation.json", [asdict(row) for row in accumulation])
    write_csv(args.output_dir / "accumulation.csv", [asdict(row) for row in accumulation])
    write_json(args.output_dir / "toy_dtypes.json", asdict(toy))
    write_csv(args.output_dir / "toy_dtypes.csv", [asdict(toy)])
    write_json(args.output_dir / "benchmark_results.json", benchmark_rows)
    write_csv(args.output_dir / "benchmark_results.csv", benchmark_rows)
    (args.output_dir / "benchmark_table.md").write_text(make_markdown_table(benchmark_rows))
    (args.output_dir / "writeup_snippets.md").write_text(make_writeup_snippets(accumulation, toy, benchmark_rows))

    print("\naccumulation results")
    for row in accumulation:
        print(f"{row.name}: {row.result} ({row.dtype}), abs_error={row.absolute_error}")

    print("\ntoy dtype results")
    print(json.dumps(asdict(toy), indent=2))

    print(f"\nwrote {args.output_dir / 'writeup_snippets.md'}")
    print(f"wrote {args.output_dir / 'benchmark_table.md'}")


if __name__ == "__main__":
    main()
