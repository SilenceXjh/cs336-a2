from __future__ import annotations

import csv
import gc
import json
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from cs336_basics.model import BasicsTransformerLM


MODEL_SIZES: dict[str, dict[str, int]] = {
    "small": {"d_model": 768, "d_ff": 3072, "num_layers": 12, "num_heads": 12},
    "medium": {"d_model": 1024, "d_ff": 4096, "num_layers": 24, "num_heads": 16},
    "large": {"d_model": 1280, "d_ff": 5120, "num_layers": 36, "num_heads": 20},
    "xl": {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32},
    "10B": {"d_model": 4608, "d_ff": 12288, "num_layers": 50, "num_heads": 36},
}
MODEL_CONFIG_KEYS = ("d_model", "d_ff", "num_layers", "num_heads")


def dtype_from_name(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def resolve_model_config(args: Any) -> dict[str, int]:
    config = dict(MODEL_SIZES.get(args.model_size, {}))
    for name in MODEL_CONFIG_KEYS:
        value = getattr(args, name, None)
        if value is not None:
            config[name] = value

    missing = [name for name in MODEL_CONFIG_KEYS if name not in config]
    if missing:
        missing_args = ", ".join(f"--{name.replace('_', '-')}" for name in missing)
        raise SystemExit(f"Missing model hyperparameters: pass --model-size or specify {missing_args}.")
    return config


def resolve_device(name: str, *, require_cuda: bool = False, cuda_required_message: str | None = None) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if require_cuda and device.type != "cuda":
        raise SystemExit(cuda_required_message or "This experiment requires a CUDA device.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested, but torch.cuda.is_available() is false.")
    return device


def set_torch_seed(seed: int, device: torch.device | None = None) -> None:
    torch.manual_seed(seed)
    if (device is None or device.type == "cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def initialize_cuda_context(device: torch.device) -> None:
    if device.type != "cuda":
        return
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.set_device(device_index)
    concrete_device = torch.device("cuda", device_index)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Attempting to run cuBLAS, but there was no current CUDA context!.*",
            category=UserWarning,
        )
        torch.cuda.init()
        x = torch.ones((1, 1), device=concrete_device, requires_grad=True)
        y = torch.ones((1, 1), device=concrete_device)
        (x @ y).sum().backward()
        synchronize(concrete_device)
    del x, y


def make_autocast_context(device: torch.device, dtype: torch.dtype, enabled: bool):
    if not enabled or device.type not in {"cuda", "cpu"}:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def build_transformer_lm(
    *,
    config: dict[str, int],
    vocab_size: int,
    context_length: int,
    rope_theta: float | None,
    device: torch.device,
    dtype: torch.dtype | None = None,
    compile_model: bool = False,
    compile_layers: bool = False,
) -> torch.nn.Module:
    model: torch.nn.Module = BasicsTransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        rope_theta=rope_theta,
        **config,
    ).to(device=device)
    if dtype is not None:
        model = model.to(dtype=dtype)
    if compile_layers:
        for index, layer in enumerate(model.layers):
            model.layers[index] = torch.compile(layer, fullgraph=True)
    if compile_model:
        model = torch.compile(model)
    return model


def make_lm_batch(*, vocab_size: int, batch_size: int, context_length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = torch.randint(vocab_size, (batch_size, context_length), device=device)
    targets = torch.randint(vocab_size, (batch_size, context_length), device=device)
    return inputs, targets


def parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def cleanup_cuda(device: torch.device | str | None = None) -> None:
    gc.collect()
    if not torch.cuda.is_initialized():
        return
    torch.cuda.empty_cache()
    if device is None:
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.cuda.reset_peak_memory_stats(torch.device(device))


def bytes_to_gib(value: int | float) -> float:
    return float(value) / 1024**3


def bytes_to_mib(value: int | float) -> float:
    return float(value) / 1024**2


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], *, append: bool = False, write_empty: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if write_empty:
            path.write_text("")
        return

    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    write_header = not append or not path.exists()
    mode = "a" if append else "w"
    with path.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
