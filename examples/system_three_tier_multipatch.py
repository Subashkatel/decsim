"""3-tier L1->L2->L3 hierarchy + LightStim multi-patch workload + Sinter-style collect()."""

from __future__ import annotations

import decsim
from decsim.workloads import from_lightstim


def main() -> None:
    workload = from_lightstim(num_patches=4, distance=3, rounds=9, p=3e-3, noise_model="si1000")

    tasks = [
        decsim.Task("1-tier MWPM", decsim.System.single_tier, workload, shots=40, seed=3),
        decsim.Task("2-tier L1->L2", decsim.System.two_tier, workload, shots=40, seed=3),
        decsim.Task("3-tier L1->L2->L3", decsim.System.three_tier, workload, shots=40, seed=3),
        decsim.Task("Multi-Patch MFD Pool", decsim.System.multi_patch, workload, shots=40, seed=3),
    ]
    rows = decsim.collect(tasks, num_workers=2)
    print(decsim.format_summary_table(rows))
    front = decsim.pareto_frontier([rep for _, rep in rows])
    print(f"\nPareto-optimal configurations (p99 vs LER): {len(front)} of {len(rows)}")


if __name__ == "__main__":
    main()
