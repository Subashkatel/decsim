"""Standalone DecoderBench example: composable 4K cryo DecoderChip microarchitecture."""

from __future__ import annotations

from decsim.benchmarks import DecoderBench
from decsim.core.engine import FRIDGE_CLOCK_250MHZ
from decsim.decoders import UnionFindDecoder
from decsim.decoders.timing import HeliosFpgaCycleModel
from decsim.hardware.controller import EventFormer
from decsim.hardware.microarch import (
    ComputeCore,
    ConvergecastTree,
    DecoderChip,
    HashedBankMemory,
    InputStage,
    PinballPredecoder,
    PortedSRAM,
    TechLibrary,
)
from decsim.workloads import multi_patch_memory


def main() -> None:
    workload = multi_patch_memory(num_patches=1, distance=5, rounds=5, p=3e-3, noise_model="si1000")
    fp_cryo = TechLibrary.estimate_footprint(tech="cryo_cmos_4k", num_pes=49, sram_kb=32.0)

    chips = [
        (
            "4-Bank SRAM + Helios UF",
            DecoderChip(
                name="sram4_uf",
                input_stage=InputStage(num_slots=2, embedded_event_former=EventFormer()),
                memory=PortedSRAM(num_banks=4, ports_per_bank=1),
                core=ComputeCore(decoder=UnionFindDecoder(), timing=HeliosFpgaCycleModel()),
                interconnect=ConvergecastTree(num_leaves=64),
                clock=FRIDGE_CLOCK_250MHZ,
                footprint=fp_cryo,
            ),
        ),
        (
            "22-Bank Hashed + Pinball DVFS + Helios UF",
            DecoderChip(
                name="pinball22_uf",
                input_stage=InputStage(num_slots=2, embedded_event_former=EventFormer()),
                predecoder=PinballPredecoder(hp_defect_threshold=4),
                memory=HashedBankMemory(num_banks=22),
                core=ComputeCore(decoder=UnionFindDecoder(), timing=HeliosFpgaCycleModel()),
                interconnect=ConvergecastTree(num_leaves=64),
                clock=FRIDGE_CLOCK_250MHZ,
                footprint=fp_cryo,
            ),
        ),
    ]

    print(
        "| DecoderChip | LER | Mean Cyc | Bank Conflicts | Mean (us) | L_cutoff^2 (us) | 4K OK? |"
    )
    print("|---|---:|---:|---:|---:|---:|---|")
    for label, chip in chips:
        res = DecoderBench(decoder=chip, workload=workload, k_tolerance=2.0).run(shots=100, seed=1)
        print(
            f"| {label} | {res.logical_error_rate:.3f} | {res.mean_cycles:.1f} | "
            f"{res.mean_bank_conflict_cycles:.2f} | {res.mean_us:.3f} | "
            f"{res.k_tolerant_cutoff_us:.3f} | {res.feasible_4k} |"
        )


if __name__ == "__main__":
    main()
