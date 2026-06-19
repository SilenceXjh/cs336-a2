from __future__ import annotations

import math
import timeit
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn


@dataclass
class _ShardMetadata:
    param: nn.Parameter
    original_shape: torch.Size
    original_numel: int
    shard_numel: int
    shard_start: int
    shard_end: int
    local_shard: torch.Tensor


@dataclass
class _PendingGradientSync:
    param: nn.Parameter
    metadata: _ShardMetadata
    full_grad: torch.Tensor
    handle: Any | None


class FullyShardedDataParallel(nn.Module):
    """Small FSDP wrapper for the assignment model.

    Linear and Embedding weights are stored as local FP32 shards between
    operations. They are all-gathered into full weights just before use, and
    their full gradients are reduced and sliced back to the owning shard before
    the optimizer step.
    """

    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.module = module
        self.compute_dtype = compute_dtype
        self.last_gradient_sync_time_s = 0.0

        self.rank = dist.get_rank() if self._distributed_initialized else 0
        self.world_size = dist.get_world_size() if self._distributed_initialized else 1

        self._sharded_parameter_ids: set[int] = set()
        self._metadata_by_param_id: dict[int, _ShardMetadata] = {}
        self._pending_gradient_syncs: list[_PendingGradientSync] = []
        self._hook_handles: list[Any] = []

        self._broadcast_model_state()
        self._shard_supported_module_weights()

    @property
    def _distributed_initialized(self) -> bool:
        return dist.is_available() and dist.is_initialized()

    @property
    def _distributed_ready(self) -> bool:
        return self._distributed_initialized and self.world_size > 1

    def forward(self, *inputs: Any, **kwargs: Any) -> Any:
        return self.module(*inputs, **kwargs)

    def _broadcast_model_state(self) -> None:
        if not self._distributed_initialized:
            return
        for tensor in self.module.state_dict().values():
            dist.broadcast(tensor, src=0)

    def _is_sharded_module(self, module: nn.Module) -> bool:
        try:
            from cs336_basics.model import Embedding, Linear
        except ImportError:
            return False
        return isinstance(module, (Linear, Embedding))

    def _shard_supported_module_weights(self) -> None:
        for child_module in self.module.modules():
            if not self._is_sharded_module(child_module):
                continue
            param: nn.Parameter = child_module.weight
            if id(param) in self._metadata_by_param_id:
                continue

            metadata = self._shard_parameter(param)
            self._metadata_by_param_id[id(param)] = metadata
            self._sharded_parameter_ids.add(id(param))

            self._hook_handles.append(child_module.register_forward_pre_hook(self._make_all_gather_hook(metadata)))
            self._hook_handles.append(child_module.register_forward_hook(self._make_restore_shard_hook(metadata)))
            self._hook_handles.append(child_module.register_full_backward_pre_hook(self._make_backward_all_gather_hook(metadata)))
            self._hook_handles.append(param.register_post_accumulate_grad_hook(self._make_reduce_scatter_hook(metadata)))

    @torch.no_grad()
    def _shard_parameter(self, param: nn.Parameter) -> _ShardMetadata:
        full = param.data.detach().to(torch.float32).contiguous().flatten()
        original_numel = full.numel()
        shard_numel = math.ceil(original_numel / self.world_size)
        shard_start = self.rank * shard_numel
        shard_end = min(shard_start + shard_numel, original_numel)

        local_shard = torch.zeros(shard_numel, device=full.device, dtype=torch.float32)
        if shard_start < shard_end:
            local_shard[: shard_end - shard_start].copy_(full[shard_start:shard_end])

        metadata = _ShardMetadata(
            param=param,
            original_shape=param.data.shape,
            original_numel=original_numel,
            shard_numel=shard_numel,
            shard_start=shard_start,
            shard_end=shard_end,
            local_shard=local_shard,
        )
        param.data = metadata.local_shard
        param.grad = None
        return metadata

    def _make_all_gather_hook(self, metadata: _ShardMetadata) -> Any:
        def hook(module: nn.Module, inputs: tuple[Any, ...]) -> None:
            self._all_gather_weight(metadata)

        return hook

    def _make_backward_all_gather_hook(self, metadata: _ShardMetadata) -> Any:
        def hook(module: nn.Module, grad_output: tuple[torch.Tensor, ...]) -> None:
            self._all_gather_weight(metadata)
            metadata.param.grad = None

        return hook

    def _make_restore_shard_hook(self, metadata: _ShardMetadata) -> Any:
        def hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            self._restore_local_shard(metadata)

        return hook

    def _make_reduce_scatter_hook(self, metadata: _ShardMetadata) -> Any:
        def hook(param: nn.Parameter) -> None:
            grad = param.grad
            if grad is None:
                self._restore_local_shard(metadata)
                return
            if grad.is_sparse:
                raise ValueError("FullyShardedDataParallel only supports dense gradients.")

            full_grad = grad.detach().to(torch.float32).contiguous()
            if full_grad.numel() != metadata.original_numel:
                raise RuntimeError(
                    f"Expected full gradient with {metadata.original_numel} elements, got {full_grad.numel()} elements."
                )

            handle = None
            if self._distributed_ready:
                handle = dist.all_reduce(full_grad, op=dist.ReduceOp.SUM, async_op=True)
            self._pending_gradient_syncs.append(_PendingGradientSync(param=param, metadata=metadata, full_grad=full_grad, handle=handle))

        return hook

    @torch.no_grad()
    def _all_gather_weight(self, metadata: _ShardMetadata) -> None:
        local = metadata.local_shard
        if self.compute_dtype is not None:
            local = local.to(self.compute_dtype)

        if self._distributed_ready:
            gathered = [torch.empty_like(local) for _ in range(self.world_size)]
            dist.all_gather(gathered, local)
            flat = torch.cat(gathered, dim=0)[: metadata.original_numel]
        else:
            flat = local[: metadata.original_numel]

        metadata.param.data = flat.view(metadata.original_shape).contiguous()

    @torch.no_grad()
    def _restore_local_shard(self, metadata: _ShardMetadata) -> None:
        metadata.param.data = metadata.local_shard

    @torch.no_grad()
    def _finish_sharded_gradient_syncs(self) -> None:
        for pending in self._pending_gradient_syncs:
            if pending.handle is not None:
                pending.handle.wait()
            if self._distributed_ready:
                pending.full_grad.div_(self.world_size)

            flat_grad = pending.full_grad.flatten()
            local_grad = torch.zeros_like(pending.metadata.local_shard)
            shard_start = pending.metadata.shard_start
            shard_end = pending.metadata.shard_end
            if shard_start < shard_end:
                local_grad[: shard_end - shard_start].copy_(flat_grad[shard_start:shard_end])

            pending.param.data = pending.metadata.local_shard
            pending.param.grad = local_grad

        self._pending_gradient_syncs.clear()

    @torch.no_grad()
    def _finish_replicated_gradient_syncs(self) -> None:
        if not self._distributed_ready:
            return

        for param in self.module.parameters():
            if id(param) in self._sharded_parameter_ids or param.grad is None:
                continue
            if param.grad.is_sparse:
                raise ValueError("FullyShardedDataParallel only supports dense gradients.")
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=False)
            param.grad.div_(self.world_size)

    def finish_gradient_synchronization(self) -> None:
        start = timeit.default_timer()
        self._finish_sharded_gradient_syncs()
        self._finish_replicated_gradient_syncs()
        self.last_gradient_sync_time_s = timeit.default_timer() - start

    @torch.no_grad()
    def gather_full_params(self) -> dict[str, torch.Tensor]:
        full_params: dict[str, torch.Tensor] = {}
        for name, param in self.module.named_parameters():
            metadata = self._metadata_by_param_id.get(id(param))
            if metadata is None:
                full_params[name] = param.detach().clone()
                continue

            local = metadata.local_shard
            if self._distributed_ready:
                gathered = [torch.empty_like(local) for _ in range(self.world_size)]
                dist.all_gather(gathered, local)
                flat = torch.cat(gathered, dim=0)[: metadata.original_numel]
            else:
                flat = local[: metadata.original_numel]
            full_params[name] = flat.view(metadata.original_shape).detach().clone()

        return full_params


FSDP = FullyShardedDataParallel
