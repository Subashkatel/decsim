"""Hardware-grounded link presets with EvidenceTag and ThermalDomain annotations."""

from __future__ import annotations

from decsim.engine import Engine, ns_to_ticks, us_to_ticks
from decsim.interfaces import EvidenceTag, ThermalDomain
from decsim.links.channels import Channel, PacketReplication, ReliableChannel


def THQLink(
    *,
    engine: Engine | None = None,
    bandwidth_bps: float = 800e9,
    latency_ns: float = 1472.0,
    jitter_ns: float = 86.0,
    seed: int = 0,
) -> Channel:
    """THQ-Link (`arXiv:2608.03948`): Tianhe TH-Express 800G link (2.944 us measured RTT)."""
    return Channel(
        engine=engine,
        bandwidth_bps=bandwidth_bps,
        latency_ticks=ns_to_ticks(latency_ns),
        jitter_std_ticks=ns_to_ticks(jitter_ns),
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
    bandwidth_bps: float = 100e9,
    latency_us: float = 1.92,
    jitter_ns: float = 18.0,
    bit_error_rate: float = 1e-15,
    seed: int = 0,
) -> PacketReplication:
    """NVQLink (`arXiv:2510.25213`): 100G RoCEv2/RDMA FPGA-to-GPU link (3.839 us RTT, BER<1e-15)."""
    lanes = [
        Channel(
            engine=engine,
            bandwidth_bps=bandwidth_bps,
            latency_ticks=us_to_ticks(latency_us),
            jitter_std_ticks=ns_to_ticks(jitter_ns),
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
    bandwidth_bps: float = 25e9,
    latency_ns: float = 71.2,
    jitter_ps: float = 2600.0,
    seed: int = 0,
) -> Channel:
    """QubiC ZCU216 GTY fiber (`arXiv:2506.09856`): 25 Gbps/lane, 71.2 +/- 2.6 ns one-way."""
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
