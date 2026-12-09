# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental, non-preemptive resource-aware admission (RAAS V1)."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager


@dataclass(frozen=True)
class RaasConfig:
    enabled: bool = False
    increase: int = 8
    decrease: float = 0.75
    check_seconds: float = 1.0
    low_seconds: float = 5.0
    low: float = 0.85
    high: float = 0.95
    cooldown: float = 5.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("raas.enabled must be a boolean")
        if not isinstance(self.increase, int) or self.increase < 1:
            raise ValueError("raas.increase must be a positive integer")
        if not 0 < self.decrease < 1 or not 0 <= self.low < self.high <= 1:
            raise ValueError("Invalid RAAS decrease or pressure thresholds")
        for value in (self.check_seconds, self.low_seconds, self.cooldown):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("RAAS timing intervals must be finite and positive")


class ResourceAwareAdmission:
    """Additive-increase/multiplicative-decrease admission controller.

    The caller applies ``limit`` only to new admissions.

    ``now`` is a monotonic timestamp. ``preemptions`` is a cumulative count
    within this controller's lifetime, not a per-step delta. Retired prefix
    blocks must count as allocatable when computing ``pressure``.
    """

    def __init__(self, maximum: int, config: RaasConfig) -> None:
        if maximum < 1:
            raise ValueError("RAAS maximum admission must be positive")
        self.config = config
        self.maximum = maximum
        self.limit = maximum
        self.last_check = -math.inf
        self.last_shrink = -math.inf
        self.low_since: float | None = None
        self.seen_preemptions = 0
        self.pending_preemption = False
        self.checks = 0
        self.shrinks = 0
        self.expands = 0

    def should_check(self, now: float, preemptions: int) -> bool:
        return (
            preemptions > self.seen_preemptions
            or now - self.last_check >= self.config.check_seconds
            or (
                self.pending_preemption
                and now - self.last_shrink >= self.config.check_seconds
            )
        )

    def update(
        self,
        now: float,
        pressure: float,
        running: int,
        waiting: int,
        preemptions: int,
    ) -> str | None:
        """Return a reason only when the admission limit actually changes."""
        if not 0 <= pressure <= 1 or preemptions < self.seen_preemptions:
            raise ValueError("Invalid KV pressure or decreasing preemption counter")
        new_preemptions = preemptions - self.seen_preemptions
        self.seen_preemptions = preemptions
        self.pending_preemption |= new_preemptions > 0
        config = self.config
        emergency = (
            self.pending_preemption and now - self.last_shrink >= config.check_seconds
        )
        if not emergency and now - self.last_check < config.check_seconds:
            return None
        self.last_check = now
        self.checks += 1
        old_limit = self.limit
        draining = running > self.limit
        cooling_down = now - self.last_shrink < config.cooldown
        if emergency or (not draining and not cooling_down and pressure > config.high):
            reason = "new_preemption" if emergency else "high_kv_pressure"
            if emergency:
                self.pending_preemption = False
            self.limit = max(1, math.floor(self.limit * config.decrease))
            self.last_shrink = now
            self.low_since = None
            if self.limit != old_limit:
                self.shrinks += 1
                return reason
        elif (
            pressure < config.low
            and not new_preemptions
            and not self.pending_preemption
        ):
            if self.low_since is None:
                self.low_since = now
            if (
                not draining
                and not cooling_down
                and now - self.low_since >= config.low_seconds
                and waiting > 0
                and running >= self.limit
            ):
                self.limit = min(self.maximum, self.limit + config.increase)
                if self.limit != old_limit:
                    self.expands += 1
                    self.low_since = now
                    return "low_pressure_with_waiting"
        else:
            self.low_since = None
        return None


def kv_cache_pressure(manager: "KVCacheManager") -> float:
    """Use the tightest actual pool, including reclaimable blocks as free."""
    pools = {manager.block_pool}
    pools.update(m.block_pool for m in manager.coordinator.single_type_managers)
    return max(pool.get_usage() for pool in pools)
