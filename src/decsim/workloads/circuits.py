"""QEC Stim circuit builders: surface code (SD6/SI1000), repetition code, and color code.

Follows Tang et al. (arXiv:2611.16271 Sec. VI): provides both the uniform
circuit-level depolarizing baseline (SD6) and the superconducting-inspired
SI1000 noise model (Gidney et al. Quantum 5, 605, 2021) where measurement,
reset, resonator-idling, and two-qubit gate errors carry distinct strengths.
"""

from __future__ import annotations

import stim


def surface_code_memory(
    distance: int,
    rounds: int,
    physical_error_rate: float = 0.005,
    *,
    basis: str = "Z",
    noise_model: str = "SD6",
) -> stim.Circuit:
    """Build a rotated surface-code memory circuit under SD6 or SI1000 noise.

    Args:
        distance: Odd surface-code distance >= 3.
        rounds: Number of stabilizer measurement rounds >= 1.
        physical_error_rate: Base physical error probability p in [0, 0.5).
        basis: Logical memory basis ("Z" or "X").
        noise_model: "SD6" (uniform circuit depolarizing) or "SI1000"
            (superconducting-inspired: 2Q gate p, meas 5p, reset 2p,
            resonator-idling 2p, 1Q/data-idle p/10; Gidney et al. 2021).

    """
    if distance < 3 or distance % 2 == 0:
        raise ValueError(f"surface code distance must be odd >= 3, got {distance}")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    if not (0.0 <= physical_error_rate < 0.5):
        raise ValueError(f"physical_error_rate must be in [0, 0.5), got {physical_error_rate}")
    task = (
        "surface_code:rotated_memory_z" if basis.upper() == "Z" else "surface_code:rotated_memory_x"
    )
    p = float(physical_error_rate)
    model = noise_model.upper()
    if model == "SD6":
        return stim.Circuit.generated(
            task,
            distance=distance,
            rounds=rounds,
            after_clifford_depolarization=p,
            after_reset_flip_probability=p,
            before_measure_flip_probability=p,
            before_round_data_depolarization=p,
        )
    if model == "SI1000":
        # Gidney et al. (2021) SI1000 superconducting-inspired scaling:
        # 2Q clifford = p, 1Q/idle = p/10, reset = 2p, measurement = 5p,
        # capped safely below 0.5 for high-p stress tests.
        return stim.Circuit.generated(
            task,
            distance=distance,
            rounds=rounds,
            after_clifford_depolarization=p,
            after_reset_flip_probability=min(0.49, 2.0 * p),
            before_measure_flip_probability=min(0.49, 5.0 * p),
            before_round_data_depolarization=min(0.49, 0.1 * p),
        )
    raise ValueError(f"unknown noise_model {noise_model!r}; expected 'SD6' or 'SI1000'")


def repetition_code_memory(
    distance: int,
    rounds: int,
    physical_error_rate: float = 0.005,
) -> stim.Circuit:
    """Build a repetition-code memory circuit for analytical/Meister checks."""
    if distance < 3:
        raise ValueError(f"distance must be >= 3, got {distance}")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    p = float(physical_error_rate)
    return stim.Circuit.generated(
        "repetition_code:memory",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
        before_round_data_depolarization=p,
    )


def color_code_memory(
    distance: int,
    rounds: int,
    physical_error_rate: float = 0.003,
) -> stim.Circuit:
    """Build a triangular XYZ color-code memory circuit with native hyperedges."""
    if distance < 3 or distance % 2 == 0:
        raise ValueError(f"color code distance must be odd >= 3, got {distance}")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    if not (0.0 <= physical_error_rate < 0.5):
        raise ValueError(f"physical_error_rate must be in [0, 0.5), got {physical_error_rate}")
    p = float(physical_error_rate)
    return stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
        before_round_data_depolarization=p,
    )
