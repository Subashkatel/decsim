"""Quantum workloads: Stim, LightStim, multi-patch memory, and lattice surgery.

All multi-patch workloads carry real Stim circuits and `FaultCatalog`s (giving
true DEMs and real logical error rates, never synthetic coin flips) together
with patch roles, entanglement graphs, and non-Clifford T-gate barrier rounds.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Sequence

import stim

from decsim.workloads.circuits import color_code_memory, surface_code_memory
from decsim.workloads.dem import FaultCatalog, TimingCatalog


@dataclasses.dataclass(frozen=True)
class PatchStream:
    """One logical patch's circuit, fault/timing catalog, and execution metadata."""

    patch_id: str
    circuit: stim.Circuit | None
    catalog: FaultCatalog | TimingCatalog
    distance: int
    total_rounds: int
    zone_name: str = "compute"
    role: str = "data"  # "data" | "ancilla" | "magic_factory" | "routing"
    is_critical: bool = False
    is_multi_patch: bool = False
    t_barrier_rounds: tuple[int, ...] = ()
    entangled_with: tuple[str, ...] = ()
    deadline_us: float | None = None
    start_offset_ticks: int = 0


@dataclasses.dataclass(frozen=True)
class Workload:
    """Single-patch or multi-patch QEC workload consumed by `System`."""

    name: str
    patches: tuple[PatchStream, ...]
    noise_model: str = "si1000"
    p: float = 1e-3

    @property
    def num_patches(self) -> int:
        """Total number of logical patches in this workload."""
        return len(self.patches)

    @property
    def primary_patch(self) -> PatchStream:
        """Convenience accessor for single-patch workloads."""
        return self.patches[0]

    @classmethod
    def timing_trace(
        cls,
        *,
        num_patches: int = 1,
        distance: int = 9,
        total_rounds: int = 90,
        t_barrier_rounds: Sequence[int] = (),
        bits_per_round: int | None = None,
        start_offsets_ticks: Sequence[int] | None = None,
        batch_timing_rounds: bool = True,
        deadline_us: float | None = None,
        name: str = "timing_trace",
        noise_model: str = "trace",
        p: float = 0.0,
    ) -> Workload:
        """Build a zero-Stim timing/queueing trace `Workload` driven through real `System`."""
        if num_patches <= 0:
            raise ValueError(f"num_patches must be >= 1, got {num_patches!r}")
        if start_offsets_ticks is not None:
            if len(start_offsets_ticks) != num_patches:
                raise ValueError(
                    f"start_offsets_ticks len ({len(start_offsets_ticks)}) != {num_patches}"
                )
            if any(int(t) < 0 for t in start_offsets_ticks):
                raise ValueError("start_offsets_ticks entries must be >= 0")
        cat = TimingCatalog(
            round_count=total_rounds,
            distance=distance,
            bits_per_round=bits_per_round,
            batch_timing_rounds=batch_timing_rounds,
        )
        barriers = tuple(sorted({int(r) for r in t_barrier_rounds}))
        if any(r < 0 or r >= total_rounds for r in barriers):
            raise ValueError(
                f"t_barrier_rounds must lie in [0, {total_rounds}), got {t_barrier_rounds!r}"
            )
        patches = tuple(
            PatchStream(
                patch_id=f"P{i}",
                circuit=None,
                catalog=cat,
                distance=distance,
                total_rounds=total_rounds,
                t_barrier_rounds=barriers,
                deadline_us=deadline_us,
                start_offset_ticks=int(start_offsets_ticks[i])
                if start_offsets_ticks is not None
                else 0,
            )
            for i in range(num_patches)
        )
        return cls(name=name, patches=patches, noise_model=noise_model, p=p)


def from_stim(
    circuit: stim.Circuit,
    *,
    name: str = "stim_circuit",
    patch_id: str = "P0",
    distance: int = 3,
    t_barrier_rounds: Sequence[int] = (),
    zone_name: str = "compute",
    noise_model: str = "custom",
    p: float = 0.0,
    round_count: int | None = None,
    fold_final_layer: bool = False,
    decompose_errors: bool = True,
) -> Workload:
    """Wrap any user-supplied `stim.Circuit` as a single-patch `Workload`.

    Pass `decompose_errors=False` for hypergraph codes (color codes, qLDPC /
    Bivariate Bicycle codes) consumed by `BPOSDDecoder`, `RelayBPDecoder`, or
    `TesseractDecoder`.
    """
    cat = FaultCatalog(
        circuit,
        decompose_errors=decompose_errors,
        round_count=round_count,
        fold_final_layer=fold_final_layer,
    )
    patch = PatchStream(
        patch_id=patch_id,
        circuit=circuit,
        catalog=cat,
        distance=distance,
        total_rounds=cat.num_rounds,
        zone_name=zone_name,
        t_barrier_rounds=tuple(int(r) for r in t_barrier_rounds),
    )
    return Workload(name=name, patches=(patch,), noise_model=noise_model, p=p)


def mismatched_workload(
    actual_circuit: stim.Circuit,
    nominal_circuit: stim.Circuit,
    *,
    name: str = "mismatched_prior",
    patch_id: str = "P0",
    distance: int = 3,
    t_barrier_rounds: Sequence[int] = (),
    zone_name: str = "compute",
    noise_model: str = "mismatched",
    p: float = 0.0,
    decompose_errors: bool = True,
) -> Workload:
    """Sample syndromes from `actual_circuit` while decoding with `nominal_circuit`'s DEM."""
    if actual_circuit.num_detectors != nominal_circuit.num_detectors:
        raise ValueError(
            f"actual_circuit detectors ({actual_circuit.num_detectors}) != "
            f"nominal_circuit detectors ({nominal_circuit.num_detectors})"
        )
    if actual_circuit.num_observables != nominal_circuit.num_observables:
        raise ValueError(
            f"actual_circuit observables ({actual_circuit.num_observables}) != "
            f"nominal_circuit observables ({nominal_circuit.num_observables})"
        )
    cat = FaultCatalog(nominal_circuit, decompose_errors=decompose_errors)
    patch = PatchStream(
        patch_id=patch_id,
        circuit=actual_circuit,
        catalog=cat,
        distance=distance,
        total_rounds=cat.num_rounds,
        zone_name=zone_name,
        t_barrier_rounds=tuple(int(r) for r in t_barrier_rounds),
    )
    return Workload(name=name, patches=(patch,), noise_model=noise_model, p=p)


def color_code_workload(
    *,
    distance: int = 5,
    rounds: int = 5,
    p: float = 3e-3,
    t_barrier_rounds: Sequence[int] = (),
) -> Workload:
    """Build a hypergraph color-code memory `Workload` (`decompose_errors=False`)."""
    circ = color_code_memory(distance=distance, rounds=rounds, physical_error_rate=p)
    return from_stim(
        circ,
        name=f"color_code_d{distance}_r{rounds}",
        distance=distance,
        t_barrier_rounds=t_barrier_rounds,
        noise_model="sd6",
        p=p,
        decompose_errors=False,
    )


def bivariate_bicycle_memory(
    *,
    orders: tuple[int, int] = (6, 6),
    rounds: int = 3,
    p: float = 3e-3,
    distance: int = 6,
    t_barrier_rounds: Sequence[int] = (),
) -> Workload:
    """Build a Bravyi et al. (2308.07915) Bivariate Bicycle qLDPC `Workload` via optional `qldpc`.

    Defaults to the canonical `[[72, 12, 6]]` code (`orders=(6, 6)`,
    `A = x^3 + y + y^2`, `B = y^3 + x + x^2`) with `decompose_errors=False`
    for hypergraph decoders (`BPOSDDecoder`, `RelayBPDecoder`, `TesseractDecoder`).
    """
    try:
        sympy = importlib.import_module("sympy")
        q_codes = importlib.import_module("qldpc.codes")
        q_circuits = importlib.import_module("qldpc.circuits")
    except ImportError as exc:
        raise ImportError(
            "bivariate_bicycle_memory requires optional `qldpc` (`pip install '.[test]'`)"
        ) from exc
    x, y = sympy.symbols("x y")
    bb = q_codes.BBCode(orders=orders, poly_a=x**3 + y + y**2, poly_b=y**3 + x + x**2)
    circ = q_circuits.get_memory_experiment(
        bb,
        num_rounds=rounds,
        noise_model=q_circuits.DepolarizingNoiseModel(p=float(p)),
    )
    return from_stim(
        circ,
        name=f"bb_{orders[0]}x{orders[1]}_r{rounds}",
        distance=distance,
        t_barrier_rounds=t_barrier_rounds,
        noise_model="depolarizing",
        p=p,
        decompose_errors=False,
    )


def multi_patch_memory(
    *,
    num_patches: int = 4,
    distance: int = 3,
    rounds: int = 9,
    p: float = 2e-3,
    noise_model: str = "si1000",
    basis: str = "z",
    t_barrier_interval: int = 0,
) -> Workload:
    """Create `num_patches` independent logical memory patches with real Stim DEMs."""
    if num_patches <= 0:
        raise ValueError("num_patches must be >= 1")
    circuit = surface_code_memory(
        distance=distance,
        rounds=rounds,
        physical_error_rate=p,
        noise_model=noise_model,
        basis=basis,
    )
    cat = FaultCatalog(circuit)
    barriers = (
        tuple(range(t_barrier_interval, rounds, t_barrier_interval))
        if t_barrier_interval > 0
        else ()
    )
    patches = tuple(
        PatchStream(
            patch_id=f"P{i}",
            circuit=circuit,
            catalog=cat,
            distance=distance,
            total_rounds=cat.num_rounds,
            is_critical=(i == 0 and bool(barriers)),
            t_barrier_rounds=barriers,
        )
        for i in range(num_patches)
    )
    return Workload(
        name=f"multi_patch_memory_{num_patches}x_d{distance}_r{rounds}",
        patches=patches,
        noise_model=noise_model,
        p=p,
    )


def from_lightstim(
    *,
    num_patches: int = 4,
    distance: int = 3,
    rounds: int = 12,
    p: float = 2e-3,
    noise_model: str = "si1000",
    t_gate_rounds: Sequence[int] | None = None,
    couplings: Sequence[tuple[int, int]] | None = None,
    shared_barriers: bool = False,
) -> Workload:
    """LightStim-style multi-patch Clifford+T workload with real DEMs & barriers.

    Combines real Stim fault catalogs per patch with explicit cross-patch
    entanglement edges (`couplings`) and non-Clifford T-gate barrier rounds
    for multi-patch scheduler (SWIPER/Triage) and PauliFrame studies.
    """
    if num_patches <= 0:
        raise ValueError("num_patches must be >= 1")
    circuit = surface_code_memory(
        distance=distance, rounds=rounds, physical_error_rate=p, noise_model=noise_model
    )
    cat = FaultCatalog(circuit)
    t_rounds = (
        tuple(int(r) for r in t_gate_rounds)
        if t_gate_rounds is not None
        else tuple(r for r in range(distance, rounds, max(1, distance)))
    )
    pairs = (
        list(couplings) if couplings is not None else [(i, i + 1) for i in range(num_patches - 1)]
    )
    neighbors: dict[int, list[str]] = {i: [] for i in range(num_patches)}
    for a, b in pairs:
        if 0 <= a < num_patches and 0 <= b < num_patches and a != b:
            neighbors[a].append(f"P{b}")
            neighbors[b].append(f"P{a}")

    patches: list[PatchStream] = []
    for i in range(num_patches):
        ent = tuple(sorted(set(neighbors[i])))
        patches.append(
            PatchStream(
                patch_id=f"P{i}",
                circuit=circuit,
                catalog=cat,
                distance=distance,
                total_rounds=cat.num_rounds,
                role="data" if i > 0 else "compute_critical",
                is_critical=(i == 0),
                is_multi_patch=bool(ent),
                t_barrier_rounds=t_rounds if (shared_barriers or i % 2 == 0) else (),
                entangled_with=ent,
            )
        )
    return Workload(
        name=f"lightstim_{num_patches}p_d{distance}_r{rounds}",
        patches=tuple(patches),
        noise_model=noise_model,
        p=p,
    )


def multi_patch_circuits(
    name: str,
    *,
    distance: int = 3,
    rounds: int = 12,
    p: float = 2e-3,
    noise_model: str = "si1000",
) -> Workload:
    """Named multi-patch QEC circuit benchmarks with real Stim DEMs.

    Supported names:
    - `bell_surgery`: 2 data patches + 1 routing ancilla with lattice-surgery merge
    - `ghz_4patch`: 4-patch entangled GHZ chain with non-Clifford barriers
    - `magic_state_injection`: 1 compute patch + 1 magic-factory patch
    - `t_factory_plus_compute`: 4 compute patches + 2 magic-state factory patches
    """
    key = name.lower().strip()
    if key == "bell_surgery":
        return from_lightstim(
            num_patches=3,
            distance=distance,
            rounds=rounds,
            p=p,
            noise_model=noise_model,
            t_gate_rounds=(max(1, rounds // 2),),
            couplings=((0, 2), (1, 2)),
        )
    if key == "ghz_4patch":
        return from_lightstim(
            num_patches=4,
            distance=distance,
            rounds=rounds,
            p=p,
            noise_model=noise_model,
            t_gate_rounds=tuple(range(distance, rounds, max(1, distance))),
            couplings=((0, 1), (1, 2), (2, 3)),
        )
    if key == "magic_state_injection":
        circuit = surface_code_memory(
            distance=distance, rounds=rounds, physical_error_rate=p, noise_model=noise_model
        )
        cat = FaultCatalog(circuit)
        t_rounds = tuple(range(distance, rounds, max(1, distance)))
        return Workload(
            name=f"magic_state_injection_d{distance}_r{rounds}",
            patches=(
                PatchStream(
                    patch_id="compute_0",
                    circuit=circuit,
                    catalog=cat,
                    distance=distance,
                    total_rounds=cat.num_rounds,
                    zone_name="compute",
                    role="data",
                    is_critical=True,
                    is_multi_patch=True,
                    t_barrier_rounds=t_rounds,
                    entangled_with=("factory_0",),
                ),
                PatchStream(
                    patch_id="factory_0",
                    circuit=circuit,
                    catalog=cat,
                    distance=distance,
                    total_rounds=cat.num_rounds,
                    zone_name="magic_factory",
                    role="magic_factory",
                    is_critical=True,
                    is_multi_patch=True,
                    t_barrier_rounds=t_rounds,
                    entangled_with=("compute_0",),
                ),
            ),
            noise_model=noise_model,
            p=p,
        )
    if key == "t_factory_plus_compute":
        circuit = surface_code_memory(
            distance=distance, rounds=rounds, physical_error_rate=p, noise_model=noise_model
        )
        cat = FaultCatalog(circuit)
        t_rounds = tuple(range(distance, rounds, max(1, distance)))
        patches: list[PatchStream] = []
        for i in range(4):
            patches.append(
                PatchStream(
                    patch_id=f"compute_{i}",
                    circuit=circuit,
                    catalog=cat,
                    distance=distance,
                    total_rounds=cat.num_rounds,
                    zone_name="compute",
                    role="data",
                    is_critical=(i < 2),
                    is_multi_patch=True,
                    t_barrier_rounds=t_rounds if i < 2 else (),
                    entangled_with=(f"factory_{i % 2}",),
                )
            )
        for j in range(2):
            patches.append(
                PatchStream(
                    patch_id=f"factory_{j}",
                    circuit=circuit,
                    catalog=cat,
                    distance=distance,
                    total_rounds=cat.num_rounds,
                    zone_name="magic_factory",
                    role="magic_factory",
                    is_critical=True,
                    is_multi_patch=True,
                    t_barrier_rounds=t_rounds,
                    entangled_with=(f"compute_{j}", f"compute_{j + 2}"),
                )
            )
        return Workload(
            name=f"t_factory_plus_compute_d{distance}_r{rounds}",
            patches=tuple(patches),
            noise_model=noise_model,
            p=p,
        )
    raise ValueError(
        f"unknown multi_patch_circuits preset {name!r}; choose from "
        "'bell_surgery', 'ghz_4patch', 'magic_state_injection', 't_factory_plus_compute'"
    )


def lattice_surgery_program(
    *,
    num_data_patches: int = 2,
    merge_rounds: int = 3,
    split_rounds: int = 3,
    cycles: int = 2,
    distance: int = 3,
    p: float = 2e-3,
    noise_model: str = "si1000",
) -> Workload:
    """Lattice-surgery schedule alternating merge and split epochs across patches."""
    total_rounds = max(distance, cycles * (merge_rounds + split_rounds))
    barriers = tuple(
        (c + 1) * (merge_rounds + split_rounds) - 1
        for c in range(cycles)
        if (c + 1) * (merge_rounds + split_rounds) - 1 < total_rounds
    )
    return from_lightstim(
        num_patches=num_data_patches + 1,
        distance=distance,
        rounds=total_rounds,
        p=p,
        noise_model=noise_model,
        t_gate_rounds=barriers,
        couplings=tuple((i, num_data_patches) for i in range(num_data_patches)),
        shared_barriers=True,
    )
