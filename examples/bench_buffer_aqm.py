"""Standalone BufferBench example: capacity sweep, OpenRAM ports, DART-Q spill, and AQM."""

from __future__ import annotations

from decsim.benchmarks import BufferBench, HeavyTailConsumer, PoissonDriver
from decsim.core.engine import Clock
from decsim.observe.analytics import dartq_sram_fit_boundary
from decsim.transport import PIE, CoDel, PortedSyndromeBuffer, RegionBuffer, SyndromeBuffer


def main() -> None:
    driver = PoissonDriver(count=400, rate_per_us=0.9, size_bits=1024, seed=7)

    configs = [
        ("Drop-Tail (cap=8)", SyndromeBuffer(capacity_units=8, on_full="drop")),
        ("PIE AQM (cap=16)", SyndromeBuffer(capacity_units=16, on_full="drop", aqm=PIE(seed=1))),
        ("CoDel AQM (cap=16)", SyndromeBuffer(capacity_units=16, on_full="drop", aqm=CoDel())),
        (
            "OpenRAM 1R1W SRAM",
            PortedSyndromeBuffer(
                capacity_units=16, read_ports=1, write_ports=1, clock=Clock(mhz=250.0)
            ),
        ),
        (
            f"DART-Q RegionBuffer (B*={dartq_sram_fit_boundary(4096, 1024)})",
            RegionBuffer(max_regions=16, sram_capacity_bits=4096, on_full="drop"),
        ),
    ]
    print("| Buffer Config | Admitted | Dropped | Spilled | ECN | Peak | p99 Sojourn (us) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for label, buf in configs:
        # Paired common random numbers across every buffer configuration
        consumer = HeavyTailConsumer(fast_us=0.8, tail_us=6.0, tail_prob=0.05, seed=7)
        res = BufferBench(buffer=buf, driver=driver, service_ticks_fn=consumer).run()
        print(
            f"| {label} | {res.admitted} | {res.dropped} | {res.spilled} | "
            f"{res.ecn_marks} | {res.peak_units} | {res.p99_sojourn_us:.2f} |"
        )


if __name__ == "__main__":
    main()
