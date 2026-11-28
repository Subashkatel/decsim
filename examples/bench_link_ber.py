"""Standalone LinkBench example: Soft-RoCE BER, NVQLink replication, CryoSerDes, DECONET."""

from __future__ import annotations

from decsim.benchmarks import LinkBench, PeriodicDriver
from decsim.core.engine import ticks_to_us
from decsim.transport import (
    BacklineRoCE,
    Channel,
    CryoSerDes,
    DeconetTreeGridFabric,
    Mesh2DFabric,
    NVQLink,
    THQLink,
)


def main() -> None:
    driver = PeriodicDriver(count=200, period_us=1.0, size_bits=1024)
    links = [
        ("THQ-Link (800G)", THQLink(seed=1)),
        ("CryoSerDes (4K)", CryoSerDes(seed=1)),
        ("Lossy Raw Link (BER=5e-4)", Channel(bit_error_rate=5e-4, latency_ticks=500_000, seed=1)),
        ("Soft-RoCE (BER=5e-4, rtx=7)", BacklineRoCE(bit_error_rate=5e-4, seed=1)),
        ("NVQLink 3x Replication (BER=5e-4)", NVQLink(copies=3, bit_error_rate=5e-4, seed=1)),
    ]
    print("| Link Model | Delivered | Dropped | Retries | Mean (us) | p99 (us) | Power (mW) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for label, lnk in links:
        res = LinkBench(link=lnk, driver=driver).run()
        print(
            f"| {label} | {res.delivered} | {res.dropped} | {res.retransmissions} | "
            f"{res.mean_latency_us:.3f} | {res.p99_latency_us:.3f} | {res.average_power_mw:.2f} |"
        )

    mesh = Mesh2DFabric(width=16, height=16)
    deconet = DeconetTreeGridFabric(width=16, height=16, leaf_tile=2, tree_radix=2)
    m_us = ticks_to_us(mesh.transfer_latency_ticks((0, 0), (15, 15), 256))
    d_us = ticks_to_us(deconet.transfer_latency_ticks((0, 0), (15, 15), 256))
    print(
        f"\n16x16 Corner-to-Corner Latency: Mesh2D={m_us:.3f} us vs DECONET Tree-Grid={d_us:.3f} us"
    )


if __name__ == "__main__":
    main()
