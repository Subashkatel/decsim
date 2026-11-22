"""Locked, versioned canonical QEC systems benchmark suites (`v1.0`)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

from decsim.qpu import (
    QPU,
    Distillation15To1,
    NeutralAtomQpu,
    PeriodicClock,
    SuperconductingQpu,
    Zone,
)
from decsim.workloads import Workload, lattice_surgery_program, multi_patch_memory

SUITE_VERSION = "v1.0"


@dataclasses.dataclass(frozen=True)
class BenchmarkSuite:
    """Versioned specification for a canonical QEC benchmark workload & QPU."""

    suite_id: str
    version: str
    description: str
    distance: int
    rounds: int
    p: float
    noise_model: str
    num_patches: int
    deadline_us: float | None
    _workload_fn: Callable[[int, int, float], Workload]
    _qpu_fn: Callable[[int], QPU]

    def build_workload(
        self,
        *,
        distance: int | None = None,
        rounds: int | None = None,
        p: float | None = None,
    ) -> Workload:
        """Instantiate the locked Stim workload (with optional d/rounds/p overrides)."""
        d = self.distance if distance is None else distance
        r = self.rounds if rounds is None else rounds
        err = self.p if p is None else p
        return self._workload_fn(d, r, err)

    def build_qpu(self, *, seed: int = 0) -> QPU:
        """Instantiate the suite's paired QPU timing/noise/factory model."""
        return self._qpu_fn(seed)


def _sc_qpu(seed: int) -> QPU:
    return SuperconductingQpu(round_us=1.0, seed=seed)


def _sc_burst_qpu(seed: int) -> QPU:
    return QPU(
        name="sc_burst_qpu",
        zones={
            "compute": Zone(
                name="compute",
                round_clock=PeriodicClock(round_us=1.0),
                base_error_rate=3e-3,
                burst_prob=0.04,
                burst_error_multiplier=8.0,
            )
        },
        seed=seed,
    )


def _sc_factory_qpu(seed: int) -> QPU:
    return QPU(
        name="sc_surgery_qpu",
        zones={"compute": Zone(name="compute", round_clock=PeriodicClock(round_us=1.0))},
        magic_factory=Distillation15To1(p_in=1e-3, cycle_ticks=15_000_000, seed=seed),
        seed=seed,
    )


def _neutral_atom_qpu(seed: int) -> QPU:
    return NeutralAtomQpu(erasure_rate=0.05, seed=seed)


_SUITES: dict[str, BenchmarkSuite] = {
    "sc-si1000": BenchmarkSuite(
        suite_id="sc-si1000",
        version=SUITE_VERSION,
        description="Superconducting rotated surface-code memory (SI1000, 1 us rounds).",
        distance=5,
        rounds=15,
        p=3e-3,
        noise_model="si1000",
        num_patches=1,
        deadline_us=10.0,
        _workload_fn=lambda d, r, p: multi_patch_memory(
            num_patches=1, distance=d, rounds=r, p=p, noise_model="si1000"
        ),
        _qpu_fn=_sc_qpu,
    ),
    "sc-sd6": BenchmarkSuite(
        suite_id="sc-sd6",
        version=SUITE_VERSION,
        description="Standard depolarizing circuit-level surface-code memory (SD6, 1 us rounds).",
        distance=5,
        rounds=15,
        p=3e-3,
        noise_model="sd6",
        num_patches=1,
        deadline_us=10.0,
        _workload_fn=lambda d, r, p: multi_patch_memory(
            num_patches=1, distance=d, rounds=r, p=p, noise_model="sd6"
        ),
        _qpu_fn=_sc_qpu,
    ),
    "sc-burst": BenchmarkSuite(
        suite_id="sc-burst",
        version=SUITE_VERSION,
        description="Superconducting SI1000 with correlated burst injection (queue-recovery test).",
        distance=5,
        rounds=15,
        p=3e-3,
        noise_model="si1000",
        num_patches=1,
        deadline_us=10.0,
        _workload_fn=lambda d, r, p: multi_patch_memory(
            num_patches=1, distance=d, rounds=r, p=p, noise_model="si1000"
        ),
        _qpu_fn=_sc_burst_qpu,
    ),
    "sc-erasure": BenchmarkSuite(
        suite_id="sc-erasure",
        version=SUITE_VERSION,
        description="Neutral-atom heralded erasure sideband (5% erasure) + shuttling round clock.",
        distance=5,
        rounds=10,
        p=3e-3,
        noise_model="sd6",
        num_patches=1,
        deadline_us=5000.0,
        _workload_fn=lambda d, r, p: multi_patch_memory(
            num_patches=1, distance=d, rounds=r, p=p, noise_model="sd6"
        ),
        _qpu_fn=_neutral_atom_qpu,
    ),
    "lattice-surgery-ff": BenchmarkSuite(
        suite_id="lattice-surgery-ff",
        version=SUITE_VERSION,
        description="Multi-patch lattice surgery with non-Clifford T-gate feed-forward barriers.",
        distance=3,
        rounds=12,
        p=3e-3,
        noise_model="si1000",
        num_patches=3,
        deadline_us=12.0,
        _workload_fn=lambda d, r, p: lattice_surgery_program(
            num_data_patches=2,
            merge_rounds=max(1, r // 4),
            split_rounds=max(1, r // 4),
            cycles=2,
            distance=d,
            p=p,
            noise_model="si1000",
        ),
        _qpu_fn=_sc_factory_qpu,
    ),
    "multipatch-contention": BenchmarkSuite(
        suite_id="multipatch-contention",
        version=SUITE_VERSION,
        description="4-patch concurrent superconducting memory contending on shared decoder pool.",
        distance=3,
        rounds=12,
        p=4e-3,
        noise_model="si1000",
        num_patches=4,
        deadline_us=10.0,
        _workload_fn=lambda d, r, p: multi_patch_memory(
            num_patches=4, distance=d, rounds=r, p=p, noise_model="si1000"
        ),
        _qpu_fn=_sc_qpu,
    ),
}


def list_suites() -> list[BenchmarkSuite]:
    """Return all registered canonical benchmark suites in stable order."""
    return [_SUITES[k] for k in sorted(_SUITES)]


def get_suite(suite_id: str) -> BenchmarkSuite:
    """Look up a canonical benchmark suite by ID."""
    if suite_id not in _SUITES:
        raise KeyError(f"Unknown suite {suite_id!r}; available: {sorted(_SUITES)}")
    return _SUITES[suite_id]
