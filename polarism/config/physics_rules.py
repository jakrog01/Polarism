"""Shared sign constraints for scalar and batched physics coefficients."""

PHYSICS_POSITIVE = frozenset({"hbar", "m_eff"})
PHYSICS_NONNEGATIVE = frozenset({
    "gamma_C", "gamma_R", "gamma_I", "gamma_A", "R", "R_IA", "R_AI", "kappa",
    "g_C", "g_R", "g_I", "kinetic_relaxation_eta", "reservoir_diffusion_I",
    "reservoir_diffusion_A", "reservoir_diffusion_R",
})
