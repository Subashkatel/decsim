"""Honest external-paper replication 2: ARIES (arXiv:2610.17058).

Replicates:
- Figs. 6 & 8: Cryogenic 4K bidirectional SerDes bandwidth & transceiver power
  across ARIES QISA Levels 1, 1(SIMD), 2, 3, 4, 5 for SC surface code (t_r=400 ns,
  E_bit=0.5 pJ/bit, Aurora 8B/10B eta=0.8, 4K thermal budget P_budget=1.5 W).

Uses ONLY public `decsim` APIs: custom `RoundPacker` emitting bidirectional
`TransferItem(direction="issue"/"return")` with 8B/10B encoding, `Channel` with
`energy_pj_per_bit=0.5` and `ThermalDomain(stage="4K")`, `LinkModel.telemetry_by_stage()`,
and `System.run()` `ThermalSummary`.
"""

from __future__ import annotations

import json
import math
from typing import Any

import decsim as ds
from decsim.controller.controller import Controller, RoundPacker
from decsim.decoders.backends import UnionFindDecoder
from decsim.dem.circuits import surface_code_memory
from decsim.interfaces import SyndromePacket, ThermalDomain, TransferItem
from decsim.links.channels import Channel
from decsim.qpu.qpu import SuperconductingQpu
from decsim.timing.models import FixedLatency
from decsim.windows.schemes import SlidingWindow
from decsim.workloads.workloads import from_stim

# Published ARIES Fig. 6 & Fig. 8 vector values for 3 representative benchmarks
# (Ising 100q, Factoring CI 9269q, Mod. Exp. 9851q)
ARIES_PUBLISHED_SC = {
    "Ising-100": {
        "logical_qubits": 100,
        "levels": {
            "ISA-1": {"bw_issue_gbps": 56200.0, "bw_return_gbps": 8710.0, "power_w": 32.4},
            "ISA-1(SIMD)": {"bw_issue_gbps": 692.0, "bw_return_gbps": 372.0, "power_w": 0.537},
            "ISA-2": {"bw_issue_gbps": 115.0, "bw_return_gbps": 55.0, "power_w": 0.0851},
            "ISA-3": {"bw_issue_gbps": 4.79, "bw_return_gbps": 0.977, "power_w": 0.00288},
            "ISA-4": {"bw_issue_gbps": 3.24, "bw_return_gbps": 0.324, "power_w": 0.00178},
            "ISA-5": {"bw_issue_gbps": 6.17, "bw_return_gbps": 0.0, "power_w": 0.00309},
        },
    },
    "Fact.CI-9269": {
        "logical_qubits": 9269,
        "levels": {
            "ISA-1": {"bw_issue_gbps": 7.59e6, "bw_return_gbps": 1.29e6, "power_w": 4470.0},
            "ISA-1(SIMD)": {"bw_issue_gbps": 44700.0, "bw_return_gbps": 46800.0, "power_w": 45.7},
            "ISA-2": {"bw_issue_gbps": 7410.0, "bw_return_gbps": 3890.0, "power_w": 5.62},
            "ISA-3": {"bw_issue_gbps": 11.5, "bw_return_gbps": 2.75, "power_w": 0.00708},
            "ISA-4": {"bw_issue_gbps": 7.76, "bw_return_gbps": 2.24, "power_w": 0.00501},
            "ISA-5": {"bw_issue_gbps": 53.7, "bw_return_gbps": 0.0158, "power_w": 0.0269},
        },
    },
    "Mod.Exp.-9851": {
        "logical_qubits": 9851,
        "levels": {
            "ISA-1": {"bw_issue_gbps": 1.05e7, "bw_return_gbps": 1.78e6, "power_w": 6170.0},
            "ISA-1(SIMD)": {"bw_issue_gbps": 63100.0, "bw_return_gbps": 64600.0, "power_w": 63.1},
            "ISA-2": {"bw_issue_gbps": 10500.0, "bw_return_gbps": 5370.0, "power_w": 7.94},
            "ISA-3": {"bw_issue_gbps": 8.71, "bw_return_gbps": 1.95, "power_w": 0.00525},
            "ISA-4": {"bw_issue_gbps": 5.89, "bw_return_gbps": 1.41, "power_w": 0.00363},
            "ISA-5": {"bw_issue_gbps": 21.9, "bw_return_gbps": 0.00794, "power_w": 0.0110},
        },
    },
}


class AriesBidirectionalPacker(RoundPacker):
    """Packs one ARIES 400 ns QEC round into bidirectional (issue + return) wire bits.

    Applies Aurora 8B/10B line encoding (eta = 0.8 -> 1.25x wire overhead) via
    `header_bits` and exercises P4's multi-fragment `Sequence[TransferItem]` seam.
    """

    def __init__(
        self,
        *,
        issue_payload_bits_per_round: int,
        return_payload_bits_per_round: int,
        eta: float = 0.8,
    ) -> None:
        super().__init__(pack_latency_ticks=0)
        self.issue_payload_bits = issue_payload_bits_per_round
        self.return_payload_bits = return_payload_bits_per_round
        self.eta = eta

    def _with_line_coding(self, payload_bits: int) -> tuple[int, int]:
        if payload_bits <= 0:
            return 0, 0
        wire_bits = int(round(payload_bits / self.eta))
        return payload_bits, max(0, wire_bits - payload_bits)

    def pack(
        self,
        packet: SyndromePacket,
        now: int,
        *,
        deadline_ticks: int | None = None,
    ) -> tuple[list[TransferItem], int]:
        items: list[TransferItem] = []
        iss_pay, iss_hdr = self._with_line_coding(self.issue_payload_bits)
        if iss_pay > 0:
            items.append(
                TransferItem(
                    item_id=packet.round_idx * 2,
                    flow_id=f"{packet.block_id}:issue",
                    arrival_ticks=now,
                    size_bits=iss_pay,
                    header_bits=iss_hdr,
                    deadline_ticks=deadline_ticks,
                    direction="issue",
                )
            )
        ret_pay, ret_hdr = self._with_line_coding(self.return_payload_bits)
        if ret_pay > 0:
            items.append(
                TransferItem(
                    item_id=packet.round_idx * 2 + 1,
                    flow_id=f"{packet.block_id}:return",
                    arrival_ticks=now,
                    size_bits=ret_pay,
                    header_bits=ret_hdr,
                    deadline_ticks=deadline_ticks,
                    direction="return",
                )
            )
        if not items:
            items.append(
                TransferItem(
                    item_id=packet.round_idx * 2,
                    flow_id=packet.block_id,
                    arrival_ticks=now,
                    size_bits=1,
                    header_bits=0,
                    deadline_ticks=deadline_ticks,
                    direction="return",
                )
            )
        return items, now


def run_replication() -> dict[str, Any]:
    # ARIES SC parameters: t_r = 400 ns (0.4 us), E_bit = 0.5 pJ/bit, eta = 0.8, 4K budget = 1.5 W
    t_r_s = 400e-9
    eta = 0.8
    e_bit_pj = 0.5
    budget_4k_w = 1.5

    # Small synthetic Stim carrier circuit (10 rounds @ 400 ns = 4.0 us horizon)
    circ = surface_code_memory(distance=3, rounds=9, physical_error_rate=0.001)
    wl = from_stim(circ, name="aries_carrier", distance=3, p=0.001)
    n_rounds = wl.patches[0].total_rounds

    # --- Part A: Verify decsim's 4K LinkModel energy/thermal accounting directly against Fig. 8 ---
    # Using ARIES's published per-level issue & return payload rates (before 8B/10B overhead)
    # fed through decsim's live Controller -> multi-fragment TransferItem -> 4K Channel -> System!
    rows_fig8: list[dict[str, Any]] = []
    for bench_name, bench_info in ARIES_PUBLISHED_SC.items():
        for level_name, lv in bench_info["levels"].items():
            # Convert ARIES's post-8B/10B Gbps back to payload bits per 400 ns round so
            # AriesBidirectionalPacker applies 1/eta = 1/0.8 itself cleanly:
            issue_payload_bits = int(round(lv["bw_issue_gbps"] * 1e9 * t_r_s * eta))
            return_payload_bits = int(round(lv["bw_return_gbps"] * 1e9 * t_r_s * eta))

            cryo_link = Channel(
                bandwidth_bps=1e18,  # isolate transceiver energy from queuing distortion
                latency_ticks=0,
                energy_pj_per_bit=e_bit_pj,
                thermal_domain=ThermalDomain(stage="4K", budget_mw=budget_4k_w * 1e3),
                name=f"aries_4k_{bench_name}_{level_name}",
            )
            system = ds.System(
                qpu=SuperconductingQpu(round_us=0.4),  # t_r = 400 ns
                controller=Controller(
                    packer=AriesBidirectionalPacker(
                        issue_payload_bits_per_round=issue_payload_bits,
                        return_payload_bits_per_round=return_payload_bits,
                        eta=eta,
                    )
                ),
                uplink=cryo_link,
                window_manager=SlidingWindow(commit_rounds=n_rounds, buffer_rounds=0),
                hierarchy=ds.DecodeHierarchy(
                    tiers=[
                        ds.Tier(
                            name="L1",
                            decoder=UnionFindDecoder(),
                            timing=FixedLatency(latency_ns=10.0),
                        )
                    ]
                ),
            )
            rep = system.run(wl, shots=1, seed=0)
            # Compute simulated 4K transceiver power over the active QEC window (n_rounds * t_r)
            total_horizon_s = n_rounds * t_r_s
            link_energy_j = cryo_link.stats.total_energy_pj * 1e-12
            sim_power_w = link_energy_j / total_horizon_s
            sim_bw_gbps = (cryo_link.stats.total_bits / total_horizon_s) / 1e9
            sim_4k_stage_mw = rep.thermal_summary.link_stage_mw.get("4K", 0.0)
            sim_feasible = sim_power_w <= budget_4k_w
            pub_feasible = lv["power_w"] <= budget_4k_w

            rows_fig8.append(
                {
                    "benchmark": bench_name,
                    "level": level_name,
                    "sim_bw_total_gbps": round(sim_bw_gbps, 3),
                    "pub_bw_total_gbps": round(lv["bw_issue_gbps"] + lv["bw_return_gbps"], 3),
                    "sim_power_w": float(f"{sim_power_w:.4g}"),
                    "sim_thermal_summary_4k_w": float(f"{sim_4k_stage_mw / 1e3:.4g}"),
                    "pub_power_w": lv["power_w"],
                    "rel_err_pct": round(
                        100.0 * (sim_power_w - lv["power_w"]) / max(1e-12, lv["power_w"]), 2
                    ),
                    "sim_feasible_1p5w": sim_feasible,
                    "pub_feasible_1p5w": pub_feasible,
                    "feasibility_match": sim_feasible == pub_feasible,
                }
            )

    # --- Part B: First-principles analytical check from ARIES Eq. (Sec. V.C & VI.A) ---
    # Check ISA-1 (Individual) & ISA-2 vs ISA-3/4 on d=19 SC (721 phys qubits/logical)
    # Using ARIES's exact bit-width rule: log2(#ops) + log2(#qubits)
    d_est = 19
    phys_per_log = 2 * d_est * d_est - 1  # 721 physical qubits per logical patch
    first_principles_check = []
    for bench_name, n_log in (("Ising-100", 100), ("Mod.Exp.-9851", 9851)):
        n_phys = n_log * phys_per_log
        # Level 1 Individual: 6 physical op steps per 400 ns round (init + 4 CNOT + meas)
        # s_1 = ceil(log2(8 ops)) + ceil(log2(n_phys)) bits per op; ~6 ops/round per physical qubit
        s1_bits = 3 + math.ceil(math.log2(n_phys))
        # Physical ops per 400 ns round: ~1 init + 4 CNOTs (half pairs) + 1 meas ~ 4 ops/phys qubit
        bw1_issue_gbps = (4.0 * n_phys * s1_bits / t_r_s / eta) / 1e9
        bw1_ret_gbps = (0.5 * n_phys * (1 + math.ceil(math.log2(n_phys))) / t_r_s / eta) / 1e9
        p1_w = (bw1_issue_gbps + bw1_ret_gbps) * 1e9 * (e_bit_pj * 1e-12)
        first_principles_check.append(
            {
                "benchmark": bench_name,
                "d_assumed": d_est,
                "n_phys": n_phys,
                "est_l1_power_w": float(f"{p1_w:.3g}"),
                "pub_l1_power_w": ARIES_PUBLISHED_SC[bench_name]["levels"]["ISA-1"]["power_w"],
                "violates_1p5w_by_x": round(p1_w / budget_4k_w, 1),
            }
        )

    return {
        "fig8_link_thermal_replication": rows_fig8,
        "all_feasibility_match": all(r["feasibility_match"] for r in rows_fig8),
        "first_principles_l1_check": first_principles_check,
    }


if __name__ == "__main__":
    print(json.dumps(run_replication(), indent=2))
