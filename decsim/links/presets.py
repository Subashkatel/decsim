"""Hardware-grounded link presets with EvidenceTag and ThermalDomain annotations."""

from __future__ import annotations

from decsim.engine import Engine, ns_to_ticks, us_to_ticks
from decsim.interfaces import EvidenceTag, ThermalDomain
from decsim.links.channels import Channel, PacketReplication, ReliableChannel


def THQLink(
    *,
    engine: Engine | None = None,
    bandwidth_bps: float = 100e9,
    latency_ns: float = 180.0,
    seed: int = 0,
) -> Channel:
    """THQ-Link (`arXiv:2512.16368`): low-latency FPGA-to-host optical link."""
    return Channel(
        engine=engine,
        bandwidth_bps=bandwidth_bps,
        latency_ticks=ns_to_ticks(latency_ns),
        jitter_std_ticks=ns_to_ticks(8.0),
        energy_pj_per_bit=5.0,
        thermal_domain=ThermalDomain(stage="300K"),
        evidence=EvidenceTag.MEASURED_CLASSICAL_LOOP,
        seed=seed,
        name="thq_link",
    )


def NVQLink(
    *,
    engine: Engine | None = None,
    copies: int = 2,
    bandwidth_bps: float = 400e9,
    latency_us: float = 1.6,
    bit_error_rate: float = 1e-12,
    seed: int = 0,
) -> PacketReplication:
    """NVQLink (`arXiv:2603.00334`): FPGA-to-GPU Ethernet with k-copy replication."""
    lanes = [
        Channel(
            engine=engine,
            bandwidth_bps=bandwidth_bps,
            latency_ticks=us_to_ticks(latency_us),
            jitter_std_ticks=ns_to_ticks(40.0),
            bit_error_rate=bit_error_rate,
            energy_pj_per_bit=8.0,
            thermal_domain=ThermalDomain(stage="300K"),
            evidence=EvidenceTag.MEASURED_CLASSICAL_LOOP,
            seed=seed + i,
            name=f"nvqlink_lane_{i}",
        )
        for i in range(max(1, copies))
    ]
    return PacketReplication(lanes, name="nvqlink")


def BacklineRoCE(
    *,
    engine: Engine | None = None,
    bandwidth_bps: float = 100e9,
    latency_ns: float = 650.0,
    bit_error_rate: float = 1e-12,
    retry_count: int = 7,
    seed: int = 0,
) -> ReliableChannel:
    """Room-temperature RoCEv2 / InfiniBand RDMA link (Soft-RoCE go-back-N)."""
    return ReliableChannel(
        engine=engine,
        bandwidth_bps=bandwidth_bps,
        latency_ticks=ns_to_ticks(latency_ns),
        bit_error_rate=bit_error_rate,
        retry_count=retry_count,
        energy_pj_per_bit=12.0,
        evidence=EvidenceTag.ANALYTICAL,
        seed=seed,
        name="backline_roce",
    )


def QubicGtyFiber(
    *,
    engine: Engine | None = None,
    bandwidth_bps: float = 10.3125e9,
    latency_ns: float = 140.0,
    jitter_ps: float = 200.0,
    seed: int = 0,
) -> Channel:
    """QubiC GTY optical fiber (`arXiv:2506.09856`) with sub-ns sync jitter."""
    return Channel(
        engine=engine,
        bandwidth_bps=bandwidth_bps,
        latency_ticks=ns_to_ticks(latency_ns),
        jitter_std_ticks=max(0, int(round(jitter_ps))),
        energy_pj_per_bit=4.5,
        thermal_domain=ThermalDomain(stage="300K"),
        evidence=EvidenceTag.MEASURED_FPGA,
        seed=seed,
        name="qubic_gty_fiber",
    )


def CryoSerDes(
    *,
    engine: Engine | None = None,
    bandwidth_bps: float = 10e9,
    latency_ns: float = 25.0,
    energy_pj_per_bit: float = 1.2,
    thermal_stage: str = "4K",
    budget_mw: float = 1500.0,
    seed: int = 0,
) -> Channel:
    """Cryogenic 4K-to-300K optical/SerDes interconnect (`2512.09807`, `2610.17058`)."""
    return Channel(
        engine=engine,
        bandwidth_bps=bandwidth_bps,
        latency_ticks=ns_to_ticks(latency_ns),
        jitter_std_ticks=ns_to_ticks(0.5),
        energy_pj_per_bit=energy_pj_per_bit,
        thermal_domain=ThermalDomain(stage=thermal_stage, budget_mw=budget_mw),
        evidence=EvidenceTag.POST_LAYOUT_ESTIMATE,
        seed=seed,
        name="cryo_serdes",
    )
