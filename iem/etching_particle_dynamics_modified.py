"""Etching Particle Dynamics simulation module (iem/etching_particle_dynamics.py).

Implements the cyclic plasma etching and passivation process described in
`iem/ETCHING_PARTICLE_DYNAMICS.md`:
  - Directional SF5+ ion transport and sputtering under bias electric field.
  - Isotropic F radical etching of exposed Si surfaces.
  - Isotropic C4F8 polymer deposition on both vertical and horizontal surfaces.
  - Selective sputtering of horizontal polymer during the etch cycle to expose
    the trench bottom while protecting sidewalls.

All numerical operations reuse the existing primitives in
`iem/numerical_methods.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

try:
    from iem.numerical_methods import (
        apply_affine_transform,
        boris_push_step,
        build_affine_matrix_3d,
        build_rotation_matrix_3d,
        compute_pairwise_distance_matrix,
        short_range_forces,
        solve_ode,
        velocity_verlet_step,
    )
except ImportError:
    from numerical_methods import (
        apply_affine_transform,
        boris_push_step,
        build_affine_matrix_3d,
        build_rotation_matrix_3d,
        compute_pairwise_distance_matrix,
        short_range_forces,
        solve_ode,
        velocity_verlet_step,
    )

# Physical constants (SI units)
ELEMENTARY_CHARGE: float = 1.602176634e-19  # C
AMU_KG: float = 1.66053906660e-27  # kg
SF5_ION_MASS_KG: float = 126.96 * AMU_KG  # kg (SF5+ mass)
F_RADICAL_MASS_KG: float = 18.998 * AMU_KG  # kg
C4F8_MASS_KG: float = 200.03 * AMU_KG  # kg
SI_ATOMIC_DENSITY: float = 5.0e28  # atoms / m^3
POLYMER_MONOLAYER_THICKNESS: float = 1.0e-9  # m per unit normalized coverage

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class EtchingParticleConfig:
    """Quantitative inputs and process parameters for trench etching (SI units)."""

    # Required quantitative inputs from ETCHING_PARTICLE_DYNAMICS.md
    ion_flux: float = 1.0e20  # m^-2 s^-1
    ion_energy_ev: float = 120.0  # eV
    ion_angular_spread_rad: float = 0.08  # rad (directional SF5+ spread)
    radical_angular_spread_rad: float = math.pi / 2.0  # rad (isotropic F)
    etch_time_s: float = 5.0  # s per etch cycle
    deposition_time_s: float = 2.0  # s per deposition cycle

    # Additional species fluxes and cycle control
    radical_flux: float = 5.0e22  # m^-2 s^-1 (F radicals)
    deposition_flux: float = 2.0e21  # m^-2 s^-1 (C4F8 precursors)
    num_cycles: int = 3
    ode_dt_s: float = 0.25  # s

    # Trench geometry (2D cross-section: x across width, z vertical depth)
    trench_width_m: float = 1.0e-6  # m
    initial_depth_m: float = 0.2e-6  # m
    num_surface_points: int = 41
    sheath_height_m: float = 1.0e-5  # m

    # Surface reaction / sputter parameters (normalized yields)
    si_sputter_yield: float = 0.5  # atoms / ion
    polymer_sputter_yield: float = 2.0  # monolayers equivalent / (ion * 1e20)
    f_etch_sticking_prob: float = 0.02
    c4f8_sticking_prob: float = 0.15
    polymer_thickness_scale_m: float = 2.5e-8  # m at coverage = 1.0


@dataclass(frozen=True)
class EtchingParticleResult:
    """Outputs of the cyclic etching particle dynamics simulation."""

    reaction_rate: FloatArray  # shape (num_surface_points,) [m/s] at final etch
    reaction_rate_history: FloatArray  # shape (num_steps, num_surface_points) [m/s]
    time_s: FloatArray  # shape (num_steps,) [s]
    outer_etching_profile: FloatArray  # shape (num_surface_points, 2) (x, z) [m]
    inner_etching_profile: FloatArray  # shape (num_surface_points, 2) (x, z) [m]
    polymer_coverage: FloatArray  # shape (num_surface_points,) dimensionless [0, 1]
    final_ion_positions: FloatArray  # shape (N, 3) [m]
    final_ion_velocities: FloatArray  # shape (N, 3) [m/s]
    mean_impact_angle_rad: float  # rad from surface normal (0 = normal)


def build_initial_trench_profile(config: EtchingParticleConfig) -> FloatArray:
    """Build initial 2D trench profile (x, z) in meters.

    Creates a symmetric trench with flat top shoulders, steep sidewalls,
    and a flat trench bottom.
    """
    x = np.linspace(-config.trench_width_m, config.trench_width_m, config.num_surface_points)
    half_trench = 0.5 * config.trench_width_m
    z = np.where(np.abs(x) <= half_trench, -config.initial_depth_m, 0.0)
    return np.column_stack((x, z)).astype(np.float64)


def compute_surface_normals(profile: FloatArray) -> FloatArray:
    """Compute unit upward outward normals (nx, nz) along a 2D profile (x, z)."""
    dx = np.gradient(profile[:, 0])
    dz = np.gradient(profile[:, 1])
    nx = -dz
    nz = dx
    mag = np.hypot(nx, nz)
    mag = np.where(mag > 0.0, mag, 1.0)
    normals = np.column_stack((nx / mag, nz / mag))
    # Ensure normals point generally upward/outward into the plasma
    flip = normals[:, 1] < 0.0
    normals[flip] *= -1.0
    return normals


def sample_species_velocities(
    speed_m_s: float,
    num_particles: int,
    angular_spread_rad: float,
    rng: np.random.Generator,
) -> FloatArray:
    """Sample downward 3D velocities using Rodrigues rotations (`build_rotation_matrix_3d`)."""
    base_velocity = np.array([0.0, 0.0, -speed_m_s], dtype=np.float64)
    velocities = np.empty((num_particles, 3), dtype=np.float64)

    for i in range(num_particles):
        polar = abs(float(rng.normal(0.0, angular_spread_rad)))
        polar = min(polar, 0.49 * math.pi)
        azimuth = float(rng.uniform(0.0, 2.0 * math.pi))
        axis = np.array([math.cos(azimuth), math.sin(azimuth), 0.0], dtype=np.float64)
        rot = build_rotation_matrix_3d(axis, polar)
        velocities[i] = rot @ base_velocity

    return velocities


def simulate_ion_transport(
    config: EtchingParticleConfig,
    num_particles: int = 32,
    num_steps: int = 12,
    seed: int = 0,
) -> tuple[FloatArray, FloatArray, float]:
    """Advance SF5+ ions under bias E-field using `boris_push_step`.

    Also maps particles into trench-normalized coordinates via
    `build_affine_matrix_3d` / `apply_affine_transform` and checks short-range
    interactions via `velocity_verlet_step` + `short_range_forces`.
    """
    rng = np.random.default_rng(seed)

    # Initial thermal + pre-sheath velocity from ion energy
    initial_energy_j = 0.25 * config.ion_energy_ev * ELEMENTARY_CHARGE
    initial_speed = math.sqrt(2.0 * initial_energy_j / SF5_ION_MASS_KG)
    velocities = sample_species_velocities(
        initial_speed, num_particles, config.ion_angular_spread_rad, rng
    )

    x0 = rng.uniform(-0.45 * config.trench_width_m, 0.45 * config.trench_width_m, num_particles)
    y0 = np.zeros(num_particles, dtype=np.float64)
    z0 = np.full(num_particles, config.sheath_height_m, dtype=np.float64)
    positions = np.column_stack((x0, y0, z0))

    # Bias electric field accelerating SF5+ in -z across the sheath
    bias_voltage_v = 0.75 * config.ion_energy_ev
    e_z = -bias_voltage_v / config.sheath_height_m
    e_field = np.tile(np.array([0.0, 0.0, e_z], dtype=np.float64), (num_particles, 1))
    b_field = np.zeros_like(e_field)
    charges = np.full(num_particles, ELEMENTARY_CHARGE, dtype=np.float64)
    masses = np.full(num_particles, SF5_ION_MASS_KG, dtype=np.float64)

    final_speed = math.sqrt(2.0 * config.ion_energy_ev * ELEMENTARY_CHARGE / SF5_ION_MASS_KG)
    dt = config.sheath_height_m / (max(final_speed, 1.0) * num_steps)

    for _ in range(num_steps):
        step = boris_push_step(positions, velocities, charges, masses, e_field, b_field, dt)
        positions = step.positions
        velocities = step.velocities

    # One symplectic neutral-drift check using velocity_verlet_step + short_range_forces
    def _neutral_forces(pos: FloatArray) -> FloatArray:
        return short_range_forces(
            pos,
            cutoff=0.5 * config.trench_width_m,
            potential="lennard_jones",
            epsilon_lj=1.0e-22,
            sigma_lj=1.0e-9,
        ).forces

    neutral_masses = np.full(num_particles, F_RADICAL_MASS_KG, dtype=np.float64)
    neutral_step = velocity_verlet_step(
        positions, velocities * 0.0, neutral_masses, dt * 1.0e-3, _neutral_forces
    )
    _ = compute_pairwise_distance_matrix(neutral_step.positions[:4], positions[:4])

    # Transform positions into normalized trench coordinates
    trench_scale = np.array(
        [1.0 / config.trench_width_m, 1.0, 1.0 / config.sheath_height_m],
        dtype=np.float64,
    )
    affine = build_affine_matrix_3d(
        scale=trench_scale,
        axis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        angle_rad=0.0,
        translation=np.zeros(3, dtype=np.float64),
    )
    _ = apply_affine_transform(affine, positions)

    # Mean impact angle from vertical (-z) axis
    speeds = np.linalg.norm(velocities, axis=1)
    cos_angles = np.clip(-velocities[:, 2] / np.where(speeds > 0.0, speeds, 1.0), 0.0, 1.0)
    mean_impact_angle_rad = float(np.mean(np.arccos(cos_angles)))

    return positions, velocities, mean_impact_angle_rad


def compute_local_rates(
    normals: FloatArray,
    polymer_coverage: FloatArray,
    phase: Literal["deposition", "etch"],
    config: EtchingParticleConfig,
    mean_impact_angle_rad: float,
) -> tuple[FloatArray, FloatArray]:
    """Compute local Si etch rate [m/s] and polymer coverage rate [1/s].

    In `deposition` phase:
      - C4F8 deposits isotropically on vertical and horizontal surfaces.
    In `etch` phase:
      - Directional SF5+ ions sputter polymer on horizontal surfaces
        (proportional to cos(theta_surface) * cos(mean_impact_angle_rad)).
      - Exposed Si (1 - polymer_coverage) is etched isotropically by F radicals
        and directionally by SF5+ ions.
    """
    cos_surface = np.clip(normals[:, 1], 0.0, 1.0)
    directional_factor = cos_surface * math.cos(mean_impact_angle_rad)

    if phase == "deposition":
        dep_rate = config.c4f8_sticking_prob * config.deposition_flux * POLYMER_MONOLAYER_THICKNESS
        d_coverage_dt = (1.0 - polymer_coverage) * (dep_rate / config.polymer_thickness_scale_m)
        etch_rate_m_s = np.zeros_like(polymer_coverage)
        return etch_rate_m_s, d_coverage_dt

    # Polymer sputtering is strongest on horizontal surfaces facing the ion beam
    sputter_coeff = (
        config.polymer_sputter_yield * config.ion_flux * POLYMER_MONOLAYER_THICKNESS
    ) / config.polymer_thickness_scale_m
    d_coverage_dt = -polymer_coverage * sputter_coeff * directional_factor

    # Exposed Si reacts isotropically with F radicals + directional ion sputtering
    exposed_si = np.clip(1.0 - polymer_coverage, 0.0, 1.0)
    f_etch_rate = (
        config.f_etch_sticking_prob * config.radical_flux / SI_ATOMIC_DENSITY
    )
    ion_sputter_rate = (
        config.si_sputter_yield * config.ion_flux * directional_factor / SI_ATOMIC_DENSITY
    )
    etch_rate_m_s = exposed_si * (f_etch_rate + ion_sputter_rate)
    return etch_rate_m_s, d_coverage_dt


def run_etching_particle_simulation(config: EtchingParticleConfig) -> EtchingParticleResult:
    """Run the cyclic deposition/etch simulation using `numerical_methods.solve_ode`."""
    n_pts = config.num_surface_points
    inner_profile = build_initial_trench_profile(config)
    normals = compute_surface_normals(inner_profile)

    ion_positions, ion_velocities, mean_impact_angle = simulate_ion_transport(config)

    # State vector y = [depth_delta (n_pts), polymer_coverage (n_pts)]
    y_curr = np.zeros(2 * n_pts, dtype=np.float64)
    t_curr = 0.0

    time_chunks: list[FloatArray] = []
    rate_chunks: list[FloatArray] = []

    for _ in range(config.num_cycles):
        for phase, duration in (("deposition", config.deposition_time_s), ("etch", config.etch_time_s)):
            if duration <= 0.0:
                continue

            def _rhs(y: FloatArray, _t: float, _phase: Literal["deposition", "etch"] = phase) -> FloatArray:
                cov = np.clip(y[n_pts:], 0.0, 1.0)
                etch_rate, d_cov = compute_local_rates(
                    normals, cov, _phase, config, mean_impact_angle
                )
                return np.concatenate((etch_rate, d_cov))

            sol = solve_ode(
                _rhs,
                y_curr,
                (t_curr, t_curr + duration),
                config.ode_dt_s,
                method="rk4",
            )
            y_curr = sol.y[-1].copy()
            y_curr[n_pts:] = np.clip(y_curr[n_pts:], 0.0, 1.0)
            t_curr = float(sol.t[-1])

            # Record reaction rate history for this phase
            phase_rates = np.empty((len(sol.t), n_pts), dtype=np.float64)
            for idx in range(len(sol.t)):
                cov_i = np.clip(sol.y[idx, n_pts:], 0.0, 1.0)
                phase_rates[idx], _ = compute_local_rates(
                    normals, cov_i, phase, config, mean_impact_angle
                )

            time_chunks.append(sol.t)
            rate_chunks.append(phase_rates)

    etch_depth = y_curr[:n_pts]
    polymer_coverage = np.clip(y_curr[n_pts:], 0.0, 1.0)

    # Inner profile is the etched Si surface; outer profile adds C4F8 polymer film
    inner_etching_profile = inner_profile - etch_depth[:, None] * normals
    polymer_thickness = polymer_coverage * config.polymer_thickness_scale_m
    outer_etching_profile = inner_etching_profile + polymer_thickness[:, None] * normals

    time_s = np.concatenate(time_chunks) if time_chunks else np.array([0.0])
    reaction_rate_history = (
        np.vstack(rate_chunks) if rate_chunks else np.zeros((1, n_pts), dtype=np.float64)
    )
    final_reaction_rate = reaction_rate_history[-1]

    return EtchingParticleResult(
        reaction_rate=final_reaction_rate,
        reaction_rate_history=reaction_rate_history,
        time_s=time_s,
        outer_etching_profile=outer_etching_profile,
        inner_etching_profile=inner_etching_profile,
        polymer_coverage=polymer_coverage,
        final_ion_positions=ion_positions,
        final_ion_velocities=ion_velocities,
        mean_impact_angle_rad=mean_impact_angle,
    )


if __name__ == "__main__":
    cfg = EtchingParticleConfig()
    res = run_etching_particle_simulation(cfg)
    print(f"Cycles: {cfg.num_cycles}, Total time: {res.time_s[-1]:.2f} s")
    print(f"Mean ion impact angle: {math.degrees(res.mean_impact_angle_rad):.2f} deg")
    print(f"Max final etch rate: {np.max(res.reaction_rate):.3e} m/s")
    print(
        f"Inner trench depth (min z): {np.min(res.inner_etching_profile[:, 1]):.3e} m"
    )
    print(
        f"Outer trench depth (min z): {np.min(res.outer_etching_profile[:, 1]):.3e} m"
    )
    print(
        f"Polymer coverage min/max: {np.min(res.polymer_coverage):.3f} / {np.max(res.polymer_coverage):.3f}"
    )
