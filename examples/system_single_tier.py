"""Full closed-loop 1-tier baseline with C1-C5 Eq. 1 & conditional p99 attribution."""

from __future__ import annotations

import decsim
from decsim.workloads import multi_patch_memory


def main() -> None:
    workload = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=3e-3, noise_model="si1000")
    sys_1t = decsim.System.single_tier(commit_rounds=3, buffer_rounds=3, deadline_us=10.0)
    rep = sys_1t.run(workload, shots=100, seed=42)

    print(decsim.format_summary_table([("1-tier MWPM", rep)]))
    bd = rep.breakdown
    p99 = rep.p99_breakdown
    print(
        f"\nEq. 1 Mean Breakdown (total={bd.total_us:.3f} us): "
        f"readout={bd.readout_us:.3f}, link={bd.link_us:.3f}, queue={bd.queue_us:.3f}, "
        f"decode={bd.decode_us:.3f}, feedback={bd.feedback_us:.3f}, stall={bd.stall_us:.3f}"
    )
    print(
        f"Conditional p99 Breakdown (total={p99.total_us:.3f} us): "
        f"decode={p99.decode_us:.3f}, queue={p99.queue_us:.3f}, link={p99.link_us:.3f}"
    )


if __name__ == "__main__":
    main()
