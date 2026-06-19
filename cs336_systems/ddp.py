from __future__ import annotations

import timeit
from collections import defaultdict
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors


class NaiveDistributedDataParallel(nn.Module):
    """Minimal DDP wrapper that synchronizes parameters and averages gradients."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.last_gradient_sync_time_s = 0.0
        self._broadcast_model_state()

    def forward(self, *inputs: Any, **kwargs: Any) -> Any:
        return self.module(*inputs, **kwargs)

    @property
    def _distributed_ready(self) -> bool:
        return dist.is_available() and dist.is_initialized()

    def _broadcast_model_state(self) -> None:
        if not self._distributed_ready:
            return
        for tensor in self.module.state_dict().values():
            dist.broadcast(tensor, src=0)

    def finish_gradient_synchronization(self) -> None:
        if not self._distributed_ready:
            self.last_gradient_sync_time_s = 0.0
            return

        world_size = dist.get_world_size()
        if world_size == 1:
            self.last_gradient_sync_time_s = 0.0
            return

        start = timeit.default_timer()
        for param in self.module.parameters():
            if param.grad is None:
                continue
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=False)
            param.grad.div_(world_size)
        self.last_gradient_sync_time_s = timeit.default_timer() - start


class FlatGradientDistributedDataParallel(NaiveDistributedDataParallel):
    """DDP wrapper that averages all dense gradients using flattened all-reduce calls."""

    def finish_gradient_synchronization(self) -> None:
        if not self._distributed_ready:
            self.last_gradient_sync_time_s = 0.0
            return

        world_size = dist.get_world_size()
        if world_size == 1:
            self.last_gradient_sync_time_s = 0.0
            return

        start = timeit.default_timer()
        params_by_grad_type: dict[tuple[torch.device, torch.dtype], list[nn.Parameter]] = defaultdict(list)
        for param in self.module.parameters():
            if param.grad is None:
                continue
            if param.grad.is_sparse:
                raise ValueError("FlatGradientDistributedDataParallel only supports dense gradients.")
            params_by_grad_type[(param.grad.device, param.grad.dtype)].append(param)

        for params in params_by_grad_type.values():
            grads = [param.grad for param in params]
            flat_grad = _flatten_dense_tensors(grads)
            dist.all_reduce(flat_grad, op=dist.ReduceOp.SUM, async_op=False)
            flat_grad.div_(world_size)
            for param, synced_grad in zip(params, _unflatten_dense_tensors(flat_grad, grads), strict=True):
                param.grad = synced_grad

        self.last_gradient_sync_time_s = timeit.default_timer() - start


MinimalFlatDistributedDataParallel = FlatGradientDistributedDataParallel


class OverlappedDistributedDataParallel(NaiveDistributedDataParallel):
    """DDP wrapper that asynchronously averages each parameter gradient when it is ready."""

    def __init__(self, module: nn.Module):
        super().__init__(module)
        self._gradient_sync_handles: list[Any] = []
        self._hook_handles: list[Any] = []
        self._register_gradient_hooks()

    def _register_gradient_hooks(self) -> None:
        for param in self.module.parameters():
            if not param.requires_grad:
                continue
            self._hook_handles.append(param.register_post_accumulate_grad_hook(self._make_gradient_hook()))

    def _make_gradient_hook(self) -> Any:
        def hook(param: nn.Parameter) -> None:
            if not self._distributed_ready:
                return

            world_size = dist.get_world_size()
            if world_size == 1:
                return

            grad = param.grad
            if grad is None:
                return
            if grad.is_sparse:
                raise ValueError("OverlappedDistributedDataParallel only supports dense gradients.")

            grad.div_(world_size)
            handle = dist.all_reduce(grad, op=dist.ReduceOp.SUM, async_op=True)
            self._gradient_sync_handles.append(handle)

        return hook

    def finish_gradient_synchronization(self) -> None:
        if not self._gradient_sync_handles:
            self.last_gradient_sync_time_s = 0.0
            return

        start = timeit.default_timer()
        for handle in self._gradient_sync_handles:
            handle.wait()
        self._gradient_sync_handles.clear()
        self.last_gradient_sync_time_s = timeit.default_timer() - start


DDP = OverlappedDistributedDataParallel
