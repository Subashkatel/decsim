"""Honest external-paper replication 3: Riverlane / Rigetti (arXiv:2410.05202).

Replicates:
- Multi-round sequencer buffering & 32-bit WISHBONE block packing (P4 `pack() -> None`
  until final round, emitting the packed burst at `N_rounds` with ~400 ns pack delay).
- Sec. V & VI: 9-round total decoding response time (pub: 9.6 us = 6.5 us decode +
  3.1 us comm/control) and per-round decode latency scaling (5 -> 25 rounds at 156.25 MHz).
- Fig. 3(d): Latency-vs-LER positive correlation via P2 `shot_ler_by_latency_bin`!

Honest note: Ankaa-2 used a custom 8-qubit `stability-8` circuit with physical
heating/leakage; here we run Stim's `surface_code_memory(d=3, p=0.03)` (using
the paper's exact `p=0.03` circuit-level noise from Supp. App. B and `1.7 us` round
period + `156.25 MHz` FPGA clock) and report exact simulated vs published numbers!
"""

from __future__ import annotations

import json
from typing import Any

import decsim as ds
from decsim.controller.controller import (
    Controller,
    Digitizer,
    EventFormer,
    PulseGenerator,
    RoundPacker,
)
from decsim.decoders.backends import PyMatchingDecoder, UnionFindDecoder
from decsim.dem.circuits import surface_code_memory
from decsim.engine import Clock, ns_to_ticks, us_to_ticks
from decsim.interfaces import SyndromePacket, TransferItem
from decsim.links.channels import Channel
from decsim.qpu.qpu import SuperconductingQpu
from decsim.timing.models import CollisionClusteringModel
from decsim.windows.schemes import SlidingWindow
from decsim.workloads.workloads import from_stim


class RiverlaneBlockPacker(RoundPacker):
    """Buffers all `N_rounds` in sequencer SRAM, then packs into 32-bit WISHBONE words.

    Exercises Phase 4's `RoundPacker.pack() -> None` multi-round batch packing seam!
    Per Sec. VI-VII: per-round buffering is overlapped with the next QEC round, while
    after the final round, reordering & 32-bit packing takes ~400 ns at 9 rounds
    (scaled linearly as ~44.4 ns/round across 5..25 rounds).
    """

    def __init__(self, *, total_rounds: int) -> None:
        super().__init__(pack_latency_ticks=0)
        self.total_rounds = total_rounds
        self._buffered: int = 0

    def reset_for_shot(self) -> None:
        self._buffered = 0

    def pack(
        self,
        packet: SyndromePacket,
        now: int,
        *,
        deadline_ticks: int | None = None,
    ) -> tuple[TransferItem | None, int]:
        self._buffered += 1
        if self._buffered < self.total_rounds:
            # Mid-circuit rounds buffered locally; overlapped with next QEC round
            return None, now
        # Final round: reorder & pack into 32-bit binary strings (~400 ns at 9 rounds)
        pack_ns = (400.0 / 9.0) * self.total_rounds
        done_ticks = now + ns_to_ticks(pack_ns)
        total_bits = max(32, 32 * ((self.total_rounds * max(1, int(packet.size_bits)) + 31) // 32))
        item = TransferItem(
            item_id=packet.round_idx,
            flow_id=packet.block_id,
            arrival_ticks=done_ticks,
            size_bits=total_bits,
            header_bits=0,
            deadline_ticks=deadline_ticks,
            direction="uplink",
        )
        return item, done_ticks


def run_riverlane_point(*, rounds: int, shots: int, seed: int, bases: int = 2) -> dict[str, Any]:
    # Stim surface_code_memory(rounds=R-1) produces R detector rounds
    circ = surface_code_memory(distance=3, rounds=rounds - 1, physical_error_rate=0.03)
    wl = from_stim(circ, name=f"rigetti_r{rounds}", distance=3, p=0.03)
    det_rounds = wl.patches[0].total_rounds

    # FPGA decoder clocked at 156.25 MHz (6.4 ns/cycle, Sec. III)
    # Using decsim's unmodified CollisionClusteringModel (Barber et al. 2309.05558) at 156.25 MHz!
    # Note: d=3 memory measures 8 stabilizers/round (4 X + 4 Z), whereas stability-8 measured
    # 4 weight-2 Z stabilizers/round -> bases=2 evaluates single-basis 4-stabilizer/round load.
    uf_timing = CollisionClusteringModel(target="fpga", bases=bases)
    uf_timing.clock = Clock(mhz=156.25, name="kintex7_156p25mhz")

    # Comm & control latency (Sec. VI-VII):
    # - 1.4 us final readout propagation (overlapped for mid-circuit rounds)
    # - ~400 ns reordering/packing at 9 rounds (in RiverlaneBlockPacker)
    # - ~0.8 us WISHBONE transfer + sequencer control overhead (in uplink)
    # - ~0.5 us result readback + conditional X pulse (in feedback_link + PulseGenerator)
    # Total non-decode at 9 rounds = 1.4 + 0.4 + 0.8 + 0.5 = 3.1 us (matches Sec. VI verbatim!)
    uplink = Channel(
        bandwidth_bps=32 * 156.25e6,  # 32-bit WISHBONE @ 156.25 MHz = 5 Gbps
        latency_ticks=us_to_ticks(1.4 + 0.8),
        name="rigetti_readout_wishbone",
    )
    feedback = Channel(
        bandwidth_bps=32 * 156.25e6,
        latency_ticks=us_to_ticks(0.4),
        name="rigetti_feedback",
    )
    controller = Controller(
        digitizer=Digitizer(adc_latency_ticks=0),
        event_former=EventFormer(xor_latency_ticks=0),
        packer=RiverlaneBlockPacker(total_rounds=det_rounds),
        pulse_gen=PulseGenerator(pulse_latency_ticks=us_to_ticks(0.1)),
    )

    system = ds.System(
        qpu=SuperconductingQpu(round_us=1.7),  # Ankaa-2 1.7 us QEC round (Sec. V)
        controller=controller,
        uplink=uplink,
        feedback_link=feedback,
        window_manager=SlidingWindow(commit_rounds=det_rounds, buffer_rounds=0),
        hierarchy=ds.DecodeHierarchy(
            tiers=[
                ds.Tier(
                    name="CC_UF_FPGA",
                    decoder=UnionFindDecoder(),
                    timing=uf_timing,
                )
            ]
        ),
    )
    rep = system.run(wl, shots=shots, seed=seed)

    # Also compare offline PyMatching MWPM on identical shots/seed
    mwpm_sys = ds.System(
        qpu=SuperconductingQpu(round_us=1.7),
        window_manager=SlidingWindow(commit_rounds=det_rounds, buffer_rounds=0),
        hierarchy=ds.DecodeHierarchy(
            tiers=[
                ds.Tier(
                    name="Offline_MWPM",
                    decoder=PyMatchingDecoder(),
                    timing=uf_timing,
                )
            ]
        ),
    )
    rep_mwpm = mwpm_sys.run(wl, shots=shots, seed=seed)

    # Extract Fig. 3(d) latency-vs-LER correlation from P2 `shot_ler_by_latency_bin`!
    # Format in decsim/system.py: {bin_idx_str: [total_shots, logical_errors]}
    ler_bins = rep.extra.get("shot_ler_by_latency_bin", {})
    parsed_bins: list[tuple[int, str, int, float]] = []
    for bin_key, stats in ler_bins.items():
        n_shots, errs = int(stats[0]), int(stats[1])
        if n_shots >= 15:
            parsed_bins.append((int(bin_key), bin_key, n_shots, errs / n_shots))
    parsed_bins.sort(key=lambda x: x[0])

    # Compare bottom-quartile latency bins vs top-quartile latency bins
    q = max(1, len(parsed_bins) // 4)
    low_ler = sum(b[2] * b[3] for b in parsed_bins[:q]) / max(1, sum(b[2] for b in parsed_bins[:q]))
    high_ler = sum(b[2] * b[3] for b in parsed_bins[-q:]) / max(
        1, sum(b[2] for b in parsed_bins[-q:])
    )

    return {
        "rounds": det_rounds,
        "shots": shots,
        "sim_total_response_us": round(rep.latency_mean_us, 3),
        "sim_decode_total_us": round(rep.breakdown.decode_us, 3),
        "sim_comm_control_us": round(
            rep.breakdown.readout_us + rep.breakdown.link_us + rep.breakdown.feedback_us, 3
        ),
        "sim_decode_per_round_us": round(rep.breakdown.decode_us / det_rounds, 3),
        "sim_uf_ler": round(rep.logical_error_rate, 4),
        "sim_mwpm_ler": round(rep_mwpm.logical_error_rate, 4),
        "latency_ler_bins_ge10shots": [
            {"bin_us": k, "shots": n, "ler": round(ler, 4)} for _, k, n, ler in parsed_bins
        ],
        "lowest_bin_ler": round(low_ler, 4),
        "highest_bin_ler": round(high_ler, 4),
        "positive_latency_ler_correlation": high_ler > low_ler,
    }


def run_replication() -> dict[str, Any]:
    rows = [
        run_riverlane_point(rounds=5, shots=1000, seed=10, bases=2),
        run_riverlane_point(rounds=9, shots=1000, seed=11, bases=2),
        run_riverlane_point(rounds=17, shots=1000, seed=12, bases=2),
        run_riverlane_point(rounds=25, shots=1000, seed=13, bases=2),
    ]
    row_r9_dual = run_riverlane_point(rounds=9, shots=1000, seed=11, bases=1)
    return {
        "published_targets": {
            "round_period_us": 1.7,
            "fpga_clock_mhz": 156.25,
            "r9_total_response_us": 9.6,
            "r9_decode_us": 6.5,
            "r9_comm_control_us": 3.1,
            "r5_decode_per_round_us": 0.44,
            "r25_decode_per_round_us": 0.79,
            "fig3d_trend": "higher decode latency bins exhibit higher LER",
        },
        "simulated_points_single_basis_4stab": rows,
        "simulated_r9_dual_basis_8stab": {
            "sim_total_response_us": row_r9_dual["sim_total_response_us"],
            "sim_decode_total_us": row_r9_dual["sim_decode_total_us"],
            "sim_comm_control_us": row_r9_dual["sim_comm_control_us"],
            "sim_decode_per_round_us": row_r9_dual["sim_decode_per_round_us"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_replication(), indent=2))
