from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist
from torch.optim import Optimizer


class ShardedOptimizer(Optimizer):
    """Optimizer wrapper that shards optimizer state across distributed ranks."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        optimizer_cls: type[Optimizer],
        **kwargs: Any,
    ):
        self.optimizer_cls = optimizer_cls
        self.optimizer_kwargs = kwargs
        self.rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1

        self._parameter_owners: list[tuple[torch.Tensor, int]] = []
        self._next_parameter_index = 0
        self._local_param_groups: list[dict[str, Any]] = []
        self._local_optimizer: Optimizer | None = None
        self._initializing = True

        super().__init__(params, defaults=dict(kwargs))

        self._initializing = False
        if self._has_local_params:
            self._local_optimizer = optimizer_cls(self._local_param_groups, **kwargs)
            self.state = self._local_optimizer.state

    @property
    def _distributed_ready(self) -> bool:
        return dist.is_available() and dist.is_initialized() and self.world_size > 1

    @property
    def _has_local_params(self) -> bool:
        return any(group["params"] for group in self._local_param_groups)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)

        global_group = self.param_groups[-1]
        local_group = {key: value for key, value in global_group.items() if key != "params"}
        local_params = []
        for param in global_group["params"]:
            owner = self._next_parameter_index % self.world_size
            self._parameter_owners.append((param, owner))
            if owner == self.rank:
                local_params.append(param)
            self._next_parameter_index += 1

        local_group["params"] = local_params
        self._local_param_groups.append(local_group)

        if self._initializing or not local_params:
            return

        if self._local_optimizer is not None:
            self._local_optimizer.add_param_group(local_group)
            self.state = self._local_optimizer.state
        else:
            self._local_optimizer = self.optimizer_cls(self._local_param_groups, **self.optimizer_kwargs)
            self.state = self._local_optimizer.state

    def step(self, closure: Any | None = None, **kwargs: Any) -> Any:
        loss = None
        if self._local_optimizer is not None:
            loss = self._local_optimizer.step(closure=closure, **kwargs)
        elif closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.synchronize_parameters()
        return loss

    @torch.no_grad()
    def synchronize_parameters(self) -> None:
        if not self._distributed_ready:
            return

        for param, owner in self._parameter_owners:
            dist.broadcast(param.data, src=owner)
