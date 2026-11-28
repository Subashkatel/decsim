"""Custom ~15-line plug-in example: custom CycleModel, EscalationPolicy, and DecoderChip."""

from __future__ import annotations

import decsim
from decsim.core.engine import FRIDGE_CLOCK_250MHZ
from decsim.core.interfaces import DecodeJob, DecodeResult, EvidenceTag, QueueJob, StageCycles
from decsim.decoders import PyMatchingDecoder, UnionFindDecoder
from decsim.decoders.confidence import ClusterGap
from decsim.hardware.microarch import ComputeCore, DecoderChip, HashedBankMemory, PinballPredecoder
from decsim.transport import BacklineRoCE
from decsim.workloads import multi_patch_memory


class MyCustomCycleModel:
    """Custom 10-line TimingModel: linear in defect weight + fixed setup."""

    evidence = EvidenceTag.SIMULATED_CYCLE_MODEL

    def estimate(self, job: DecodeJob, result: DecodeResult) -> StageCycles:
        del result
        return StageCycles(
            fetch=job.num_rounds,
            compute=12 + 4 * job.defect_weight,
            writeback=2,
            clock=FRIDGE_CLOCK_250MHZ,
        )


class MyHybridEscalation:
    """Custom 10-line EscalationPolicy: escalate on low gap OR high defect burst."""

    def should_escalate(self, job: DecodeJob, result: DecodeResult, now: int) -> bool:
        del now
        if not result.converged or job.defect_weight >= 6:
            return True
        return result.confidence is not None and result.confidence.score < 2.5


class MyShortestJobScheduler:
    """Custom 6-line Scheduler: dispatch smallest defect-weight window first."""

    def pop_next(self, queue: list[QueueJob], now: int) -> QueueJob:
        del now
        idx = min(range(len(queue)), key=lambda i: queue[i].defect_weight)
        return queue.pop(idx)


def main() -> None:
    l1_chip = DecoderChip(
        name="custom_l1_chip",
        predecoder=PinballPredecoder(hp_defect_threshold=3),
        memory=HashedBankMemory(num_banks=22),
        core=ComputeCore(decoder=UnionFindDecoder(), timing=MyCustomCycleModel()),
    )
    hierarchy = decsim.DecodeHierarchy(
        tiers=[
            decsim.Tier(
                name="L1",
                decoder=l1_chip,
                confidence=ClusterGap(window_aware=True),
                scheduler=MyShortestJobScheduler(),
            ),
            decsim.Tier(
                name="L2",
                decoder=PyMatchingDecoder(),
                num_units=2,
                scheduler=MyShortestJobScheduler(),
            ),
        ],
        edges=[
            decsim.TierEdge(
                src="L1",
                dst="L2",
                policy=MyHybridEscalation(),
                link=BacklineRoCE(),
            )
        ],
    )
    workload = multi_patch_memory(num_patches=1, distance=3, rounds=9, p=4e-3)
    rep = decsim.System(hierarchy=hierarchy).run(workload, shots=100, seed=9)
    print(decsim.format_summary_table([("Custom Plug-In L1->L2", rep)]))


if __name__ == "__main__":
    main()
