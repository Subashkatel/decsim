"""Core data records, evidence tags, and the 10 public plug-in contracts.

Every architectural subsystem in decsim v3 communicates through lightweight
metadata records (TransferItem, BufferUnit, QueueJob) paired with optional
quantum payloads (SyndromePacket, DecodeJob, DecodeResult). Standalone
micro-benches (BufferBench, LinkBench, QueueBench, DecoderBench) and full
closed-loop System simulations instantiate the exact same component classes.

EvidenceTag and IntegrationScope follow Tang et al. (arXiv:2611.16271 Sec. V-F
and Table VII) so simulated, post-layout, and live-QPU numbers are never
conflated.
"""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Callable, Hashable, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from decsim.core.engine import ROOM_CLOCK_1GHZ, Clock, ticks_to_us


class EvidenceTag(enum.StrEnum):
    """Provenance label for any timing, area, or power model (arXiv:2611.16271)."""

    ANALYTICAL = "analytical"
    SIMULATED_CYCLE_MODEL = "simulated_cycle_model"
    SYNTHESIS_ESTIMATE = "synthesis_estimate"
    POST_LAYOUT_ESTIMATE = "post_layout_estimate"
    MEASURED_FPGA = "measured_fpga"
    MEASURED_SILICON = "measured_silicon"
    MEASURED_CLASSICAL_LOOP = "measured_classical_loop"
    LIVE_QPU_DATA = "live_qpu_data"


class IntegrationScope(enum.StrEnum):
    """System integration boundary of a benchmark run (arXiv:2611.16271 Sec. V-F)."""

    KERNEL_ONLY = "kernel_only"
    STANDALONE_BENCH = "standalone_bench"
    OFFLINE_REPLAY = "offline_replay"
    PHYSICAL_PAULI_FEEDBACK = "physical_pauli_feedback"
    LOGICAL_FEED_FORWARD = "logical_feed_forward"


class TierContract(enum.StrEnum):
    """Typed information contract on an inter-tier TierEdge (arXiv:2611.16271)."""

    ALL_OR_FALLBACK = "all_or_fallback"
    RESIDUAL_SYNDROME = "residual_syndrome"
    PRIOR_STEERING = "prior_steering"
    TIMEOUT_FALLBACK = "timeout_fallback"
    CODE_CONCATENATION = "code_concatenation"


@dataclasses.dataclass(frozen=True)
class ThermalDomain:
    """Physical cryogenic or room-temperature cooling stage (2512.09807, 2610.17058)."""

    stage: str = "300K"
    budget_mw: float | None = None

    def __post_init__(self) -> None:
        if self.budget_mw is not None and self.budget_mw <= 0:
            raise ValueError(f"budget_mw must be > 0, got {self.budget_mw!r}")


@dataclasses.dataclass(frozen=True)
class HardwareFootprint:
    """Static resource, area, and power footprint of a hardware block or chip."""

    luts: int = 0
    ffs: int = 0
    bram_kb: float = 0.0
    dsps: int = 0
    area_mm2: float = 0.0
    dynamic_mw: float = 0.0
    static_mw: float = 0.0
    fmax_mhz: float = 0.0
    thermal_stage: str = "300K"
    evidence: EvidenceTag = EvidenceTag.ANALYTICAL

    @property
    def total_mw(self) -> float:
        """Total power dissipation in milliwatts."""
        return self.dynamic_mw + self.static_mw

    def __add__(self, other: HardwareFootprint) -> HardwareFootprint:
        return HardwareFootprint(
            luts=self.luts + other.luts,
            ffs=self.ffs + other.ffs,
            bram_kb=self.bram_kb + other.bram_kb,
            dsps=self.dsps + other.dsps,
            area_mm2=self.area_mm2 + other.area_mm2,
            dynamic_mw=self.dynamic_mw + other.dynamic_mw,
            static_mw=self.static_mw + other.static_mw,
            fmax_mhz=min(x for x in (self.fmax_mhz, other.fmax_mhz) if x > 0)
            if (self.fmax_mhz > 0 or other.fmax_mhz > 0)
            else 0.0,
            thermal_stage=self.thermal_stage,
            evidence=self.evidence,
        )


# ---------------------------------------------------------------------------
# Lightweight Metadata Records (shared by Standalone Benches & Full System)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class TransferItem:
    """One packet/message crossing an interconnect or link."""

    item_id: int
    flow_id: str | int
    arrival_ticks: int
    size_bits: int
    header_bits: int = 0
    deadline_ticks: int | None = None
    priority: int = 0
    ecn_capable: bool = True
    payload: Any = None
    direction: str = ""
    metadata: dict[str, Any] | None = None

    @property
    def total_bits(self) -> int:
        """Total wire bits including protocol header."""
        return self.size_bits + self.header_bits


@dataclasses.dataclass(frozen=True, slots=True)
class BufferUnit:
    """One storage unit (e.g., syndrome round or region) held in a buffer."""

    unit_key: tuple[Any, ...]
    stream_id: Any
    size_bits: int
    arrival_ticks: int
    deadline_ticks: int | None = None
    payload: Any = None


@dataclasses.dataclass(frozen=True, slots=True)
class QueueJob:
    """One schedulable decode task for QueueBench or a Tier's DecoderPool."""

    job_id: int
    stream_id: Any
    arrival_ticks: int
    deadline_ticks: int | None = None
    defect_weight: int = 0
    state_bytes: int = 0
    service_ticks: int | None = None
    is_auxiliary: bool = False
    is_critical: bool = False
    is_multi_patch: bool = False
    speculation_depth: int = 0
    priority: int = 0
    units_requested: int = 1
    min_units: int = 1
    payload: Any = None


@dataclasses.dataclass(frozen=True, slots=True)
class CongestionSignal:
    """Signal emitted by an AQM policy (PIE / CoDel / TailDrop) to controllers."""

    tick: int
    flow_id: Any
    kind: str  # "ecn_mark" | "drop" | "sojourn"
    sojourn_ticks: int = 0
    occupancy: int = 0


# ---------------------------------------------------------------------------
# Quantum, Decoding, Confidence & Cycle-Model Records
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class SyndromePacket:
    """One round of syndrome / detection-event data with optional sideband info.

    Supports hard binary bits, heralded erasures / atom-loss indices (2506.09936),
    leakage flags (2511.05465), and analog soft IQ / LLR vectors (2510.25213).
    """

    block_id: Any
    round_idx: int
    t_ready_ticks: int
    detectors: np.ndarray
    size_bits: int = 0
    erasure_flags: tuple[int, ...] = ()
    leakage_flags: tuple[int, ...] = ()
    soft_iq: np.ndarray | None = None
    is_final_round: bool = False
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.size_bits == 0 and self.detectors is not None:
            object.__setattr__(self, "size_bits", int(self.detectors.size))


@dataclasses.dataclass(frozen=True)
class EdgeWeightOverlay:
    """Per-shot zero-rebuild edge-weight mutation for erasure/leakage decoding."""

    zero_weight_edges: tuple[int, ...] = ()
    edge_weight_overrides: tuple[tuple[int, float], ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class GrowthStep:
    """One Union-Find growth step returned by union_find.c for Helios cycle timing."""

    edge_count: int
    hop_count: int
    growth_ticks: int
    fusion_kind: int  # 0 = none, 1 = root/touch, 2 = parity flip


@dataclasses.dataclass(frozen=True)
class ClusterGrowthEvidence:
    """Growth state emitted by C Union-Find for Helios timing & gap confidence."""

    detector_count: int
    edge_count: int
    endpoint_a: np.ndarray
    endpoint_b: np.ndarray
    length_half_ticks: np.ndarray
    logical_parity: np.ndarray
    residual_syndrome: np.ndarray
    interval_is_closed: np.ndarray
    interval_lower_tick: np.ndarray
    interval_upper_tick: np.ndarray
    steps: tuple[GrowthStep, ...]
    forest_depth: int
    weight_step: float = 0.5
    buffer_boundary_edges: np.ndarray | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class SoftConfidence:
    """Standardized soft-output / confidence metric returned by any tier."""

    score: float
    method: str
    decoded_weight: float | None = None
    complementary_weight: float | None = None
    compute_ticks: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class WindowSpec:
    """Geometry and dependency metadata for one decode window (1D temporal or 3D spatial)."""

    window_id: int
    start_round: int
    end_round: int
    commit_start: int
    commit_end: int
    kind: str = "sliding"
    depends_on: tuple[int, ...] = ()
    is_final: bool = False
    region_id: str | None = None
    detector_indices: tuple[int, ...] | None = None
    window_model: Any = dataclasses.field(default=None, repr=False, compare=False, hash=False)
    metadata: dict[str, Any] | None = dataclasses.field(
        default=None, repr=False, compare=False, hash=False
    )

    @property
    def num_rounds(self) -> int:
        """Total rounds in `[start_round, end_round)`."""
        return max(0, self.end_round - self.start_round)

    @property
    def commit_rounds(self) -> int:
        """Rounds committed by this window in `[commit_start, commit_end)`."""
        return max(0, self.commit_end - self.commit_start)


@dataclasses.dataclass(frozen=True, slots=True)
class StageCycles:
    """Microarchitectural stage-by-stage cycle breakdown for a single decode."""

    fetch: int = 0
    compute: int = 0
    confidence: int = 0
    writeback: int = 0
    bank_conflict_cycles: int = 0
    raw_hazard_cycles: int = 0
    memory_spill_ticks: int = 0
    overlap_memory: bool = False
    clock: Clock | None = None
    evidence: EvidenceTag = EvidenceTag.SIMULATED_CYCLE_MODEL

    @property
    def total_cycles(self) -> int:
        """Total clocked cycles across all pipeline stages and stalls."""
        return (
            self.fetch
            + self.compute
            + self.confidence
            + self.writeback
            + self.bank_conflict_cycles
            + self.raw_hazard_cycles
        )

    def total_ticks(self, overlap_memory: bool | None = None) -> int:
        """Total wall-clock ticks (DART-Q SUM vs MAX compute/memory overlap)."""
        clk = self.clock if self.clock is not None else ROOM_CLOCK_1GHZ
        clk_ticks = clk.cycles_to_ticks(self.total_cycles) if self.total_cycles > 0 else 0
        use_max = self.overlap_memory if overlap_memory is None else overlap_memory
        if use_max:
            return max(clk_ticks, self.memory_spill_ticks)
        return clk_ticks + self.memory_spill_ticks


@dataclasses.dataclass(frozen=True, slots=True)
class DecodeJob:
    """One window or region decode task handed to a Decoder / DecoderChip."""

    stream_id: Any
    window_id: int
    syndrome: np.ndarray
    num_rounds: int
    window_model: Any = None
    arrival_ticks: int = 0
    deadline_ticks: int | None = None
    forced_logical_class: int | None = None
    weight_overlay: EdgeWeightOverlay | None = None
    prior_weights: np.ndarray | None = None
    erasure_flags: tuple[int, ...] = ()
    is_critical: bool = False
    is_multi_patch: bool = False
    speculation_depth: int = 0
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def defect_weight(self) -> int:
        """Hamming weight (number of lit detection events) of this syndrome."""
        return int(np.count_nonzero(self.syndrome))


@dataclasses.dataclass(frozen=True, slots=True)
class DecodeResult:
    """Universal decode output supporting hard, logical-only, residual, and soft."""

    logical_flips: tuple[int, ...]
    physical_edges: np.ndarray | None = None
    residual_syndrome: np.ndarray | None = None
    updated_weights: np.ndarray | None = None
    converged: bool = True
    confidence: SoftConfidence | None = None
    cluster_evidence: ClusterGrowthEvidence | None = None
    forced_class_weight: float | None = None
    service_ticks: int = 0
    stage_cycles: StageCycles | None = None
    timed_out: bool = False
    escalated: bool = False
    tier_name: str = ""
    energy_pj: float = 0.0
    seam_flips: dict[str, frozenset[int]] | None = None
    metadata: dict[str, Any] | None = None

    @property
    def service_us(self) -> float:
        """Service time in microseconds."""
        return ticks_to_us(self.service_ticks)


# ---------------------------------------------------------------------------
# The 10 Typed Plug-In Contracts (each implementable in ~15-25 lines!)
# ---------------------------------------------------------------------------


@runtime_checkable
class Decoder(Protocol):
    """1. Algorithmic decoder: maps a DecodeJob (syndrome + model) to DecodeResult."""

    name: str

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Decode one window/region syndrome and return its DecodeResult."""
        ...


@runtime_checkable
class TimingModel(Protocol):
    """2. Decoupled hardware cycle-count / latency model for any Decoder."""

    evidence: EvidenceTag

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        """Return stage-level cycles and ticks for this decode job & evidence."""
        ...


@runtime_checkable
class PreDecoder(Protocol):
    """3. Local/cryo pre-decoder: resolves easy errors or emits residual/priors."""

    name: str

    def predecode(self, job: DecodeJob) -> DecodeResult:
        """Attempt fast local correction; set escalated=True if downstream needed."""
        ...


@runtime_checkable
class SyndromeBufferProtocol(Protocol):
    """4. Pluggable syndrome or region buffer with capacity & overflow semantics."""

    def has_room(self, size_bits: int) -> bool:
        """Return True if a write of `size_bits` can be admitted."""
        ...

    def write(self, unit: BufferUnit, now: int) -> tuple[bool, int]:
        """Admit `unit` at `now`; return (admitted, ready_tick)."""
        ...

    def read(self, keys: Sequence[tuple[Any, ...]], now: int) -> int:
        """Charge read access for `keys` at `now`; return ready_tick."""
        ...

    def release(self, unit_key: tuple[Any, ...]) -> None:
        """Free storage occupied by `unit_key`."""
        ...


@runtime_checkable
class AQMPolicy(Protocol):
    """5. Active Queue Management hook (PIE, CoDel, TailDrop, custom)."""

    def on_enqueue(
        self, item: Any, now: int, occupancy: int, capacity: int
    ) -> CongestionSignal | None:
        """Inspect arrival; return CongestionSignal(kind='drop'|'ecn_mark') or None."""
        ...

    def on_dequeue(
        self, item: Any, now: int, enqueue_tick: int, occupancy: int
    ) -> CongestionSignal | None:
        """Inspect departure sojourn time; return CongestionSignal or None."""
        ...


@runtime_checkable
class WindowManagerProtocol(Protocol):
    """6. Windowing / pipelining strategy (Sliding, Parallel, Adaptive, Spec)."""

    def plan_windows(self, total_rounds: int) -> list[WindowSpec]:
        """Return planned window geometries covering `total_rounds`."""
        ...


@runtime_checkable
class ConfidenceSignal(Protocol):
    """7. Soft-output confidence estimator (Complementary, Cluster, ExtraCluster, Q)."""

    method: str

    def score(self, job: DecodeJob, result: DecodeResult) -> SoftConfidence:
        """Compute a SoftConfidence score from a completed decode."""
        ...


@runtime_checkable
class EscalationPolicy(Protocol):
    """8. Inter-tier gating / escalation decision policy."""

    def should_escalate(self, job: DecodeJob, result: DecodeResult, now: int) -> bool:
        """Return True if this window should escalate to the next tier."""
        ...


@runtime_checkable
class Scheduler(Protocol):
    """9. Ready-queue dispatch policy for a shared decoder pool.

    Optional hooks: `pop_next_with_context(queue, now, *, running_jobs, free_units,
    total_units) -> tuple[QueueJob | None, int]`, `on_job_complete(job, now)`,
    `next_quantum_ticks(remaining_ticks, job)`, `on_preempt(job)`.
    """

    def pop_next(self, queue: list[QueueJob], now: int) -> QueueJob | None:
        """Select, remove, and return the next job from `queue`, or `None` to pause dispatch."""
        ...


@runtime_checkable
class LinkModel(Protocol):
    """10. Interconnect / channel model (latency, BW, credits, BER, hops)."""

    def send(
        self,
        item: TransferItem,
        now: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        """Transmit `item` starting at `now`; invoke callback(item, tick, dropped)."""
        ...


@runtime_checkable
class Observer(Protocol):
    """Lightweight event observer for telemetry, recording, or Perfetto traces."""

    def on_event(self, kind: str, tick: int, data: dict[str, Any]) -> None:
        """Handle one timestamped simulation event."""
        ...


@runtime_checkable
class PauliFrameProtocol(Protocol):
    """Pauli-frame register bank & non-Clifford barrier tracker.

    Optional hooks: `on_logical_op(gate, patches, now, *, metadata=None) -> int`,
    `resolve_measurement(patch_id, basis, raw_bit, now) -> int`,
    `rollback_penalty_ticks: int`, `stats: PauliFrameStats`.
    """

    def spawn_for_shot(self, num_observables: int) -> PauliFrameProtocol:
        """Create a fresh per-shot Pauli-frame instance for `num_observables`."""
        ...

    def commit(
        self,
        patch_id: object,
        window_id: Hashable,
        flips: Sequence[int],
        now: int,
        *,
        provisional: bool = False,
    ) -> int:
        """Apply logical `flips` for `(patch_id, window_id)` and return ready tick."""
        ...

    def apply_repair_delta(
        self,
        patch_id: object,
        window_id: Hashable,
        delta: Sequence[int],
        now: int,
    ) -> tuple[int, bool]:
        """Apply an explicit XOR `delta` repair; return `(ready_tick, violated_barrier)`."""
        ...

    def reset_window(self, patch_id: object, window_id: Hashable) -> None:
        """Undo previously committed flips for a squashed speculative window."""
        ...

    def cross_non_clifford_barrier(
        self,
        patch_id: object,
        up_to_window_id: int,
        *,
        window_ids: Sequence[int] | None = None,
        stall_ticks: int = 0,
    ) -> bool:
        """Record a non-Clifford T-gate barrier on `patch_id`."""
        ...

    def get_frame(self, patch_id: object) -> tuple[int, ...]:
        """Return current accumulated Pauli-frame parity tuple for `patch_id`."""
        ...

    def is_patch_violated(self, patch_id: object) -> bool:
        """Return True iff `patch_id` suffered a non-Clifford barrier violation."""
        ...


@runtime_checkable
class DigitizerProtocol(Protocol):
    """Readout ADC + IQ discriminator stage (optional: `reset_for_shot`, `reset_stats`)."""

    def process(self, packet: SyndromePacket, now: int) -> tuple[SyndromePacket, int]:
        """Process one round packet and return `(updated_packet, ready_tick)`."""
        ...


@runtime_checkable
class EventFormerProtocol(Protocol):
    """Detection-event former (optional: `reset` / `reset_for_shot`, `reset_stats`)."""

    def form(self, packet: SyndromePacket, now: int) -> tuple[SyndromePacket, int]:
        """Form detection events for `packet` and return `(updated_packet, ready_tick)`."""
        ...


@runtime_checkable
class RoundPackerProtocol(Protocol):
    """Syndrome packet framer (optional: `reset_for_shot`, `reset_stats`)."""

    def pack(
        self,
        packet: SyndromePacket,
        now: int,
        *,
        deadline_ticks: int | None = None,
    ) -> tuple[TransferItem | Sequence[TransferItem] | None, int]:
        """Frame `packet` into 0, 1, or many `TransferItem`s and return `(items, ready_tick)`."""
        ...


@runtime_checkable
class PulseGeneratorProtocol(Protocol):
    """Feed-forward pulse generator (optional: `issue_feedback_async`, `attach_engine`)."""

    def issue_feedback(self, now: int) -> int:
        """Charge pulse generation delay and return QPU arrival tick."""
        ...


@runtime_checkable
class ControllerProtocol(Protocol):
    """QPU-to-decoder readout & feed-forward controller.

    Optional hooks: `ingest_round_async(packet, now, on_ready)`,
    `send_feedback_async(now, on_landed, **context)`, `attach_engine(engine)`,
    `reset_for_shot()`, `reset_stats()`, `supports_timing_batch: bool`.
    """

    def ingest_round(
        self,
        packet: SyndromePacket,
        now: int,
        *,
        deadline_ticks: int | None = None,
    ) -> tuple[SyndromePacket, TransferItem | Sequence[TransferItem] | None, int]:
        """Ingest one QPU round and return `(packet, item_or_items_or_none, ready_tick)`."""
        ...

    def send_feedback(self, now: int) -> int:
        """Send a feed-forward correction pulse back to the QPU and return landed tick."""
        ...


@runtime_checkable
class MagicStateFactoryProtocol(Protocol):
    """Magic-state distillation or cultivation factory.

    Optional hooks: `peek_available(now, *, zone_name=None) -> int | None`,
    `reset_for_shot()`, `reset_stats()`, `attach_engine(engine)`.
    """

    def request_state(self, now: int) -> Any:
        """Request one magic state at `now` and return a `MagicStateOutcome`-like object."""
        ...


@runtime_checkable
class QPUProtocol(Protocol):
    """Quantum hardware timing, packet emission, and stall-noise model.

    Optional hooks: `magic_factory`, `next_round_tick(round_idx, now)`,
    `sample_round_burst_faults(round_faults, *, zone_name=None)`,
    `build_erasure_overlay(erasure_flags, num_edges)`, `sample_magic_error(outcome)`,
    `evidence_by_component()`, `reset_for_shot()`, `reset_stats()`,
    `supports_timing_batch: bool`.
    """

    def round_timestamps(
        self,
        num_rounds: int,
        *,
        zone_name: str | None = None,
        start_tick: int = 0,
    ) -> Sequence[int]:
        """Return completion timestamps for `num_rounds` stabilizer rounds."""
        ...

    def nominal_round_ticks(self, zone_name: str | None = None) -> int:
        """Return nominal single-round duration in ticks for `zone_name`."""
        ...

    def emit_round_packet(
        self,
        *,
        block_id: Any,
        round_idx: int,
        t_ready_ticks: int,
        detectors: np.ndarray,
        zone_name: str | None = None,
        is_final_round: bool = False,
        skip_burst: bool = False,
    ) -> SyndromePacket:
        """Emit one round's `SyndromePacket`."""
        ...

    def apply_stall(
        self,
        stall_ticks: int,
        *,
        zone_name: str | None = None,
        distance: int | None = None,
        physical_error_rate: float | None = None,
        noise_model: str | None = None,
    ) -> bool:
        """Record a QPU barrier/buffer stall; return True if idling noise flips the frame."""
        ...


@runtime_checkable
class EscalationScopeProtocol(Protocol):
    """Escalation slice geometry builder for inter-tier handoffs.

    Implementations may optionally accept `job: DecodeJob | None = None` and
    `result: DecodeResult | None = None` kwargs for defect- or confidence-adaptive scopes.
    """

    def build_slice(
        self,
        *,
        start_round: int,
        end_round: int,
        commit_start: int,
        commit_end: int,
        total_rounds: int,
    ) -> Any:
        """Return an `EscalationSlice` for the escalated window."""
        ...


@runtime_checkable
class RoundRetentionProtocol(Protocol):
    """Retains syndrome rounds across multi-tier pinning and releases them when landed."""

    def ingest(self, unit: BufferUnit, now: int) -> tuple[bool, int]:
        """Admit a round into retention storage; return `(admitted, ready_tick)`."""
        ...

    def pin(
        self,
        keys: Sequence[tuple[Any, ...]],
        *,
        holder_tier: str,
        window_id: int,
    ) -> None:
        """Add a reference hold on `keys` for `(holder_tier, window_id)`."""
        ...

    def release(
        self,
        keys: Sequence[tuple[Any, ...]],
        *,
        holder_tier: str,
        window_id: int,
        now: int,
    ) -> int:
        """Release holds for `(holder_tier, window_id)` and return freed unit count."""
        ...
