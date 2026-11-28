"""Standalone QueueBench example: 6 schedulers vs Whitt GI/G/m oracle + Chiu-Jain AIMD."""

from __future__ import annotations

from decsim.benchmarks import HeavyTailConsumer, PoissonDriver, QueueBench
from decsim.hierarchy import AimdController, jain_fairness_index
from decsim.hierarchy.schedulers import (
    FifoScheduler,
    MostCritical,
    NonPreemptiveEDF,
    PreemptiveScheduler,
    TriageDualMode,
    WorkStealingScheduler,
)
from decsim.observe.analytics import whitt_mean_wait


def main() -> None:
    driver = PoissonDriver(
        count=400,
        rate_per_us=0.9,
        num_streams=4,
        deadline_offset_ticks=10_000_000,
        seed=5,
    )

    schedulers = [
        ("FIFO", FifoScheduler()),
        ("NonPreemptive EDF", NonPreemptiveEDF()),
        ("SWIPER MostCritical (MFD)", MostCritical()),
        ("Triage Dual-Mode", TriageDualMode(congestion_threshold=6)),
        ("ZygOS Work-Stealing", WorkStealingScheduler(num_workers=2, seed=5)),
        ("Shinjuku Preemptive", PreemptiveScheduler(quantum_ticks=2_000_000)),
    ]
    print(
        "| Scheduler | Mean Wait (us) | p99 Wait (us) | DL Miss | Preempt/Steal | Jain Fairness |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for label, sched in schedulers:
        # Paired common random numbers across every scheduler policy
        consumer = HeavyTailConsumer(fast_us=0.8, tail_us=8.0, tail_prob=0.06, seed=5)
        res = QueueBench(
            scheduler=sched, num_servers=2, driver=driver, service_ticks_fn=consumer
        ).run()
        extra = res.preemptions or res.steals
        print(
            f"| {label} | {res.mean_wait_us:.2f} | {res.p99_wait_us:.2f} | "
            f"{res.deadline_miss_rate * 100:.1f}% | {extra} | {res.stream_jain_fairness:.4f} |"
        )

    w_oracle = whitt_mean_wait(arrival_rate=0.9, service_mean=1.23, servers=2, ca2=1.0, cs2=2.0)
    print(f"\nWhitt GI/G/2 analytical wait oracle: {w_oracle:.2f} us")

    c1 = AimdController(initial_rate=12.0, alpha=0.5)
    c2 = AimdController(initial_rate=1.0, alpha=0.5)
    for _ in range(60):
        cong = (c1.rate + c2.rate) > 10.0
        c1.step(congested=cong)
        c2.step(congested=cong)
    print(f"Chiu-Jain AIMD converged fairness: {jain_fairness_index([c1.rate, c2.rate]):.4f}")


if __name__ == "__main__":
    main()
