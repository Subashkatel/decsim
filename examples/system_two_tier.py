"""Full 2-tier L1->L2 simulation, baseline comparison, and Record-Once->Sweep-Fast replay."""

from __future__ import annotations

import decsim
from decsim.benchmarks import BufferBench, RecordedTraceDriver, TraceRecorder
from decsim.transport import SyndromeBuffer
from decsim.workloads import multi_patch_memory


def main() -> None:
    workload = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=4e-3, noise_model="si1000")

    r_base = decsim.System.single_tier(commit_rounds=3, buffer_rounds=3).run(
        workload, shots=100, seed=1
    )

    recorder = TraceRecorder()
    sys_2t = decsim.System.two_tier(l1_threshold=2.0, commit_rounds=3, buffer_rounds=3)
    sys_2t.observers.append(recorder)
    r_2t = sys_2t.run(workload, shots=100, seed=1)

    print(decsim.format_summary_table([("1-tier Baseline", r_base), ("2-tier L1->L2", r_2t)]))
    print(
        "\n"
        + decsim.compare_to_baseline(
            r_2t, r_base, candidate_name="2-tier", baseline_name="1-tier"
        ).summary
    )

    # Replay the captured closed-loop workload in a fast standalone BufferBench sweep
    print(f"\nReplaying {len(recorder.records)} recorded events across buffer capacities:")
    for cap in (2, 4, 8):
        b_res = BufferBench(
            buffer=SyndromeBuffer(capacity_units=cap, on_full="drop"),
            driver=RecordedTraceDriver(recorder.records),
            service_us=1.2,
        ).run()
        print(
            f"  cap={cap:2d}: admitted={b_res.admitted}, "
            f"dropped={b_res.dropped}, peak={b_res.peak_units}"
        )


if __name__ == "__main__":
    main()
