"""Fuzzy-Bayesian Control for a Nonlinear First-Order Inverted Pendulum.

A standalone, reproducible Python implementation demonstrating the core
methodology from the author's B.Eng. thesis at Harbin Institute of Technology:
1. Nonlinear first-order cart-pole (inverted pendulum) dynamics integrated via RK4
   using the thesis physical parameters (M = 1.0 kg, m = 0.1 kg, l = 0.25 m).
2. Interpretable 2D Mamdani fuzzy stabilization controller with triangular
   membership functions (5 levels for angle error E, 7 levels for angular
   velocity EC) and an explicit 5x7 linguistic rule base.
3. Multi-chain Bayesian Metropolis-Hastings MCMC estimation of fuzzy membership
   function knot parameters from a small noisy reference dataset, complete with
   Gelman-Rubin R-hat convergence diagnostics.
4. Closed-loop stabilization benchmark comparing initial heuristic membership
   functions vs. Bayesian MCMC posterior-mean membership functions, showing
   significant suppression of steady-state angular-velocity oscillation.

Run:
    python fuzzy_bayesian_pendulum.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class PendulumParams:
    """Physical parameters matching the first-order inverted pendulum benchmark."""

    M: float = 1.0  # cart mass (kg)
    m: float = 0.1  # pendulum mass (kg)
    l: float = 0.25  # half pendulum length (m), total rod length = 2l = 0.5 m
    g: float = 9.8  # gravity (m/s^2)
    f_max: float = 30.0  # actuator force saturation (N)


# 5x7 interpretable Mamdani rule table (rows: angle error E in {NB, NS, Z, PS, PB};
# cols: angular velocity EC in {NB, NM, NS, Z, PS, PM, PB}; values in [-1, 1]).
# Positive force pushes the cart right (+x) to counteract a positive (+phi) tilt.
RULE_TABLE = np.array(
    [
        [-1.00, -1.00, -1.00, -0.85, -0.55, -0.25, 0.00],  # E = NB
        [-1.00, -0.85, -0.65, -0.45, -0.15, 0.10, 0.35],   # E = NS
        [-0.75, -0.50, -0.25, 0.00, 0.25, 0.50, 0.75],     # E = Z
        [-0.35, -0.10, 0.15, 0.45, 0.65, 0.85, 1.00],      # E = PS
        [0.00, 0.25, 0.55, 0.85, 1.00, 1.00, 1.00],        # E = PB
    ],
    dtype=float,
)


def triangular_partition_5(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Evaluate 5 symmetric triangular/shoulder MFs on knots (-b, -a, 0, +a, +b)."""
    x = np.asarray(x, dtype=float)
    nb = np.clip((-a - x) / (b - a), 0.0, 1.0)
    ns = np.maximum(0.0, np.minimum((x + b) / (b - a), (0.0 - x) / a))
    z = np.maximum(0.0, 1.0 - np.abs(x) / a)
    ps = np.maximum(0.0, np.minimum(x / a, (b - x) / (b - a)))
    pb = np.clip((x - a) / (b - a), 0.0, 1.0)
    return np.stack([nb, ns, z, ps, pb], axis=-1)


def triangular_partition_7(x: np.ndarray, a: float, b: float, c: float = 6.0) -> np.ndarray:
    """Evaluate 7 symmetric triangular/shoulder MFs on knots (-c, -b, -a, 0, +a, +b, +c)."""
    x = np.asarray(x, dtype=float)
    nb = np.clip((-b - x) / (c - b), 0.0, 1.0)
    nm = np.maximum(0.0, np.minimum((x + c) / (c - b), (-a - x) / (b - a)))
    ns = np.maximum(0.0, np.minimum((x + b) / (b - a), (0.0 - x) / a))
    z = np.maximum(0.0, 1.0 - np.abs(x) / a)
    ps = np.maximum(0.0, np.minimum(x / a, (b - x) / (b - a)))
    pm = np.maximum(0.0, np.minimum((x - a) / (b - a), (c - x) / (c - b)))
    pb = np.clip((x - b) / (c - b), 0.0, 1.0)
    return np.stack([nb, nm, ns, z, ps, pm, pb], axis=-1)


def fuzzy_control_batch(
    phi: np.ndarray,
    phi_dot: np.ndarray,
    a_e: float,
    b_e: float,
    a_ec: float,
    b_ec: float,
    k_u: float,
) -> np.ndarray:
    """Vectorized 2D fuzzy stabilization controller using product inference & centroid."""
    mu_e = triangular_partition_5(phi, a_e, b_e)              # (N, 5)
    mu_ec = triangular_partition_7(phi_dot, a_ec, b_ec, 6.0)  # (N, 7)

    # Product t-norm rule firing weights: W[n, i, j] = mu_e[n, i] * mu_ec[n, j]
    weights = mu_e[:, :, None] * mu_ec[:, None, :]            # (N, 5, 7)
    num = np.sum(weights * RULE_TABLE[None, :, :], axis=(1, 2))
    den = np.sum(weights, axis=(1, 2)) + 1e-12
    return k_u * (num / den)


def pendulum_ode(state: np.ndarray, force: float, p: PendulumParams) -> np.ndarray:
    """Nonlinear first-order inverted pendulum ODE (phi = angle from upright vertical)."""
    _, x_dot, phi, phi_dot = state
    sin_p = np.sin(phi)
    cos_p = np.cos(phi)
    denom_x = 4.0 * (p.M + p.m) - 3.0 * p.m * (cos_p ** 2)
    denom_phi = p.l * denom_x

    x_ddot = (4.0 * force + 4.0 * p.m * p.l * (phi_dot ** 2) * sin_p - 3.0 * p.m * p.g * sin_p * cos_p) / denom_x
    phi_ddot = (
        3.0 * (p.M + p.m) * p.g * sin_p
        - 3.0 * p.m * p.l * (phi_dot ** 2) * sin_p * cos_p
        - 3.0 * force * cos_p
    ) / denom_phi
    return np.array([x_dot, x_ddot, phi_dot, phi_ddot], dtype=float)


def simulate_closed_loop(
    theta_ctrl: Tuple[float, float, float, float, float],
    p: PendulumParams,
    dt: float = 0.005,
    ctrl_interval: int = 4,  # 50 Hz digital zero-order hold (20 ms)
    duration: float = 6.0,
    phi0: float = 0.24,
    noise_seed: int = 7,
) -> Dict[str, np.ndarray]:
    """Simulate nonlinear closed-loop stabilization under identical digital-control conditions."""
    a_e, b_e, a_ec, b_ec, k_u = theta_ctrl
    rng = np.random.default_rng(noise_seed)
    steps = int(round(duration / dt)) + 1
    times = np.linspace(0.0, duration, steps)
    states = np.zeros((steps, 4), dtype=float)
    forces = np.zeros(steps, dtype=float)

    state = np.array([0.0, 0.0, phi0, 0.0], dtype=float)
    u_total = 0.0
    for k, t in enumerate(times):
        states[k] = state
        if k % ctrl_interval == 0:
            # Identical mild encoder/gyro sensor noise for fair comparison
            phi_meas = state[2] + rng.normal(0.0, 0.003)
            phi_dot_meas = state[3] + rng.normal(0.0, 0.025)
            u_fuzzy = float(
                fuzzy_control_batch(
                    np.array([phi_meas]),
                    np.array([phi_dot_meas]),
                    a_e,
                    b_e,
                    a_ec,
                    b_ec,
                    k_u,
                )[0]
            )
            # Proper non-minimum-phase cart-centering feedback (positive gains per LQR)
            u_cart = 2.0 * state[0] + 3.6 * state[1]
            u_total = float(np.clip(u_fuzzy + u_cart, -p.f_max, p.f_max))

        forces[k] = u_total

        if k == steps - 1:
            break

        # External angular-velocity impulse disturbance at t = 3.0 s
        if abs(t - 3.0) < 0.5 * dt:
            state = state.copy()
            state[3] += 0.75

        k1 = pendulum_ode(state, u_total, p)
        k2 = pendulum_ode(state + 0.5 * dt * k1, u_total, p)
        k3 = pendulum_ode(state + 0.5 * dt * k2, u_total, p)
        k4 = pendulum_ode(state + dt * k3, u_total, p)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return {"times": times, "states": states, "forces": forces}


def generate_small_demonstration_dataset(seed: int = 42, n_samples: int = 180) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a compact noisy demonstration dataset for Bayesian parameter estimation."""
    rng = np.random.default_rng(seed)
    phi = rng.uniform(-0.45, 0.45, size=n_samples)
    phi_dot = rng.uniform(-4.5, 4.5, size=n_samples)

    # Smooth LQR-calibrated stabilization supervisor around the upright equilibrium
    u_true = 27.0 * np.tanh((56.0 * phi + 11.2 * phi_dot) / 27.0)
    u_obs = u_true + rng.normal(0.0, 0.45, size=n_samples)
    return phi, phi_dot, u_obs


def log_posterior(
    params: np.ndarray,
    phi_data: np.ndarray,
    phi_dot_data: np.ndarray,
    u_obs: np.ndarray,
    b_e: float = 0.50,
) -> float:
    """Evaluate unnormalized log-posterior for [a_e, a_ec, b_ec, k_u, log_sigma]."""
    a_e, a_ec, b_ec, k_u, log_sigma = params

    # Structural ordering & physical support constraints within thesis domains E in [-0.5, 0.5], EC in [-6, 6]
    if not (0.05 < a_e < 0.42):
        return -np.inf
    if not (0.30 < a_ec < 2.60 and a_ec + 0.45 < b_ec < 5.50):
        return -np.inf
    if not (14.0 < k_u < 45.0 and -2.5 < log_sigma < 2.5):
        return -np.inf

    sigma = float(np.exp(log_sigma))

    # Weakly informative Gaussian priors centered on engineering intuition
    log_prior = (
        -0.5 * ((a_e - 0.22) / 0.10) ** 2
        - 0.5 * ((a_ec - 1.20) / 0.70) ** 2
        - 0.5 * ((b_ec - 2.60) / 1.00) ** 2
        - 0.5 * ((k_u - 28.0) / 8.0) ** 2
        - 0.5 * ((log_sigma - np.log(1.0)) / 0.8) ** 2
    )

    u_pred = fuzzy_control_batch(phi_data, phi_dot_data, a_e, b_e, a_ec, b_ec, k_u)
    resid = u_obs - u_pred
    n = len(u_obs)
    log_lik = -n * log_sigma - 0.5 * float(np.sum((resid / sigma) ** 2))
    return float(log_prior + log_lik)


def gelman_rubin_rhat(chains: np.ndarray) -> np.ndarray:
    """Compute Gelman-Rubin potential scale reduction factor R-hat across chains.

    Args:
        chains: Array of shape (n_chains, n_draws, n_params).
    """
    m, n, _ = chains.shape
    chain_means = np.mean(chains, axis=1)
    chain_vars = np.var(chains, axis=1, ddof=1)
    w = np.mean(chain_vars, axis=0)
    b = n * np.var(chain_means, axis=0, ddof=1)
    var_hat = ((n - 1.0) / n) * w + (1.0 / n) * b
    return np.sqrt(var_hat / np.maximum(w, 1e-12))


def run_multichain_mcmc(
    phi_data: np.ndarray,
    phi_dot_data: np.ndarray,
    u_obs: np.ndarray,
    n_chains: int = 4,
    n_draws: int = 5200,
    burn_in: int = 1200,
    seed: int = 2025,
) -> Dict[str, np.ndarray]:
    """Run multi-chain random-walk Metropolis-Hastings MCMC with burn-in tuning."""
    rng = np.random.default_rng(seed)
    base_scales = np.array([0.0080, 0.0320, 0.0600, 0.3000, 0.0250], dtype=float)
    init_center = np.array([0.24, 1.05, 2.00, 32.0, np.log(1.2)], dtype=float)

    n_params = len(init_center)
    all_chains = np.zeros((n_chains, n_draws, n_params), dtype=float)
    accept_rates = np.zeros(n_chains, dtype=float)

    for c in range(n_chains):
        # Overdispersed valid starting point per chain for rigorous R-hat diagnostics
        while True:
            cur = init_center + rng.normal(0.0, base_scales * 5.0)
            cur_lp = log_posterior(cur, phi_data, phi_dot_data, u_obs)
            if np.isfinite(cur_lp):
                break

        step_scales = base_scales.copy()
        accepted_post = 0
        recent_acc = 0
        for step in range(n_draws):
            prop = cur + rng.normal(0.0, step_scales)
            prop_lp = log_posterior(prop, phi_data, phi_dot_data, u_obs)
            if np.isfinite(prop_lp) and np.log(rng.uniform()) < (prop_lp - cur_lp):
                cur = prop
                cur_lp = prop_lp
                recent_acc += 1
                if step >= burn_in:
                    accepted_post += 1
            all_chains[c, step] = cur

            # Robbins-Monro step-size adaptation ONLY during burn-in (frozen afterward for detailed balance)
            if step < burn_in and (step + 1) % 100 == 0:
                rate = recent_acc / 100.0
                if rate < 0.22:
                    step_scales *= 0.82
                elif rate > 0.38:
                    step_scales *= 1.18
                recent_acc = 0

        accept_rates[c] = accepted_post / (n_draws - burn_in)

    post_chains = all_chains[:, burn_in:, :]
    r_hat = gelman_rubin_rhat(post_chains)
    flat = post_chains.reshape(-1, n_params)
    return {
        "chains": post_chains,
        "flat": flat,
        "mean": np.mean(flat, axis=0),
        "std": np.std(flat, axis=0),
        "q025": np.quantile(flat, 0.025, axis=0),
        "q975": np.quantile(flat, 0.975, axis=0),
        "r_hat": r_hat,
        "accept_rates": accept_rates,
    }


def save_control_comparison(
    sim_init: Dict[str, np.ndarray],
    sim_opt: Dict[str, np.ndarray],
    out_path: Path,
) -> Dict[str, float]:
    """Plot before vs. after Bayesian MCMC stabilization performance."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    t = sim_init["times"]
    steady_mask = ((t >= 1.2) & (t <= 2.95)) | ((t >= 4.2) & (t <= 6.0))

    phi_init = sim_init["states"][:, 2]
    phi_opt = sim_opt["states"][:, 2]
    w_init = sim_init["states"][:, 3]
    w_opt = sim_opt["states"][:, 3]

    w_ptp_init = float(np.ptp(w_init[steady_mask]))
    w_ptp_opt = float(np.ptp(w_opt[steady_mask]))
    w_red_pct = (w_ptp_init - w_ptp_opt) / w_ptp_init * 100.0

    phi_rmse_init = float(np.sqrt(np.mean(phi_init[steady_mask] ** 2)))
    phi_rmse_opt = float(np.sqrt(np.mean(phi_opt[steady_mask] ** 2)))

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.0), sharex=True, dpi=180)

    # Panel 1: Pendulum angle error
    ax = axes[0]
    ax.plot(t, phi_init, color="#c0392b", lw=1.6, ls="--", alpha=0.88, label="Initial Heuristic MFs")
    ax.plot(t, phi_opt, color="#1f4e79", lw=2.0, label="Bayesian MCMC Optimized MFs")
    ax.axvline(3.0, color="#666666", ls=":", lw=1.1)
    ax.text(3.05, 0.17, "Impulse disturbance\n(t = 3.0 s)", fontsize=8.5, color="#444444")
    ax.set_ylabel("Angle Error $\\phi$ (rad)")
    ax.set_title("Closed-Loop Stabilization: Initial Heuristic vs. Bayesian MCMC Fuzzy Controller", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")

    # Panel 2: Angular velocity (highlighting steady-state oscillation suppression)
    ax = axes[1]
    ax.plot(t, w_init, color="#c0392b", lw=1.5, ls="--", alpha=0.85, label=f"Initial (steady p2p: {w_ptp_init:.3f} rad/s)")
    ax.plot(t, w_opt, color="#0b6e4f", lw=2.0, label=f"MCMC Optimized (steady p2p: {w_ptp_opt:.3f} rad/s)")
    ax.axvline(3.0, color="#666666", ls=":", lw=1.1)
    ax.axvspan(1.2, 2.95, color="#f39c12", alpha=0.08, label="Steady-state evaluation window")
    ax.axvspan(4.2, 6.0, color="#f39c12", alpha=0.08)
    ax.text(
        4.35,
        -1.35,
        f"Steady-state $\\dot{{\\phi}}$ p2p\nreduced by {w_red_pct:.1f}%",
        fontsize=9.2,
        fontweight="bold",
        color="#0b6e4f",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#eef9f4", "ec": "#0b6e4f", "alpha": 0.94},
    )
    ax.set_ylabel("Angular Velocity $\\dot{\\phi}$ (rad/s)")
    ax.legend(frameon=False, loc="upper right", fontsize=8.8)

    # Panel 3: Control force
    ax = axes[2]
    ax.plot(t, sim_init["forces"], color="#c0392b", lw=1.3, ls="--", alpha=0.75, label="Initial Heuristic MFs")
    ax.plot(t, sim_opt["forces"], color="#1f4e79", lw=1.7, label="Bayesian MCMC Optimized MFs")
    ax.axvline(3.0, color="#666666", ls=":", lw=1.1)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cart Control Force F (N)")
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "w_ptp_init": w_ptp_init,
        "w_ptp_opt": w_ptp_opt,
        "w_red_pct": w_red_pct,
        "phi_rmse_init": phi_rmse_init,
        "phi_rmse_opt": phi_rmse_opt,
    }


def save_mcmc_diagnostics(
    mcmc: Dict[str, np.ndarray],
    init_ctrl: Tuple[float, float, float, float, float],
    out_path: Path,
) -> None:
    """Plot 4-chain MCMC trace convergence, posterior densities, and learned MFs."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    chains = mcmc["chains"]
    mean = mcmc["mean"]
    r_hat = mcmc["r_hat"]
    chain_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.2), dpi=180)

    # Top-left: 4-chain trace for angular velocity inner knot a_EC (index 1)
    ax = axes[0, 0]
    for c in range(chains.shape[0]):
        ax.plot(chains[c, :, 1], color=chain_colors[c], lw=0.65, alpha=0.78, label=f"Chain {c + 1}")
    ax.axhline(mean[1], color="#111111", ls="--", lw=1.2)
    y_lo, y_hi = float(np.min(chains[:, :, 1])), float(np.max(chains[:, :, 1]))
    ax.set_ylim(y_lo - 0.12 * (y_hi - y_lo), y_hi + 0.28 * (y_hi - y_lo))
    ax.set_title(f"MCMC Trace: Velocity MF Inner Knot $a_{{EC}}$  ($\\hat{{R}} = {r_hat[1]:.3f}$)")
    ax.set_xlabel("Post-burn-in Iteration")
    ax.set_ylabel("$a_{EC}$ (rad/s)")
    ax.legend(frameon=False, ncol=4, fontsize=8.0, loc="upper center")

    # Top-right: 4-chain trace for output gain K_u (index 3)
    ax = axes[0, 1]
    for c in range(chains.shape[0]):
        ax.plot(chains[c, :, 3], color=chain_colors[c], lw=0.65, alpha=0.78, label=f"Chain {c + 1}")
    ax.axhline(mean[3], color="#111111", ls="--", lw=1.2)
    ax.set_title(f"MCMC Trace: Output Gain $K_u$  ($\\hat{{R}} = {r_hat[3]:.3f}$)")
    ax.set_xlabel("Post-burn-in Iteration")
    ax.set_ylabel("$K_u$ (N)")

    # Bottom-left: Posterior density of angular velocity knot a_EC (initial vs learned)
    ax = axes[1, 0]
    ax.hist(mcmc["flat"][:, 1], bins=38, density=True, color="#1f4e79", alpha=0.72, label="Posterior samples")
    ax.axvline(mean[1], color="#0b6e4f", lw=2.0, label=f"Posterior mean ({mean[1]:.2f} rad/s)")
    ax.axvline(init_ctrl[2], color="#c0392b", lw=1.8, ls="--", label=f"Initial heuristic ({init_ctrl[2]:.2f} rad/s)")
    ax.set_title("Posterior Distribution of Velocity MF Knot $a_{EC}$")
    ax.set_xlabel("$a_{EC}$ (rad/s)")
    ax.set_ylabel("Posterior Density")
    ax.legend(frameon=False, fontsize=8.3, loc="upper right")

    # Bottom-right: Learned vs Initial Angular Velocity Triangular Membership Functions
    ax = axes[1, 1]
    grid = np.linspace(-6.0, 6.0, 500)
    mu_init = triangular_partition_7(grid, init_ctrl[2], init_ctrl[3], 6.0)
    mu_opt = triangular_partition_7(grid, float(mean[1]), float(mean[2]), 6.0)
    mf_labels = ["NB", "NM", "NS", "Z", "PS", "PM", "PB"]
    mf_colors = ["#1f77b4", "#17becf", "#2ca02c", "#111111", "#ff7f0e", "#e377c2", "#9467bd"]
    for idx in range(7):
        ax.plot(grid, mu_init[:, idx], color=mf_colors[idx], ls=":", lw=1.1, alpha=0.50)
        ax.plot(grid, mu_opt[:, idx], color=mf_colors[idx], lw=1.85, label=mf_labels[idx])
    ax.set_title("Velocity Membership Functions (Dotted: Initial, Solid: MCMC)")
    ax.set_xlabel("Angular Velocity $\\dot{\\phi}$ (rad/s)")
    ax.set_ylabel("Membership Degree $\\mu$")
    ax.set_ylim(-0.04, 1.18)
    ax.legend(frameon=False, ncol=7, fontsize=7.6, loc="upper center", columnspacing=0.8)

    fig.suptitle(
        "Bayesian MCMC Parameter Estimation & Convergence Diagnostics (4 Chains)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = PendulumParams()
    assets_dir = Path(__file__).resolve().parent / "assets"

    # 1. Small noisy demonstration dataset (N = 160)
    phi_data, phi_dot_data, u_obs = generate_small_demonstration_dataset(seed=42, n_samples=160)

    # 2. Multi-chain Bayesian Metropolis-Hastings MCMC estimation (fixed domain boundary b_E = 0.50 rad)
    mcmc = run_multichain_mcmc(phi_data, phi_dot_data, u_obs)
    names = ["a_E", "a_EC", "b_EC", "K_u", "log_sigma"]

    n_post = mcmc["chains"].shape[1]
    print(f"=== Bayesian MCMC Posterior Summary (4 Chains x {n_post} Post-Burn-In Draws) ===")
    for i, name in enumerate(names):
        print(
            f"{name:>10s}: mean={mcmc['mean'][i]:7.4f}  sd={mcmc['std'][i]:6.4f}  "
            f"95% CI=[{mcmc['q025'][i]:7.4f}, {mcmc['q975'][i]:7.4f}]  R_hat={mcmc['r_hat'][i]:.4f}"
        )
    print(f"Mean acceptance rate across 4 chains: {float(np.mean(mcmc['accept_rates'])) * 100:.1f}%")

    # 3. Closed-loop nonlinear inverted pendulum verification (100% identical plant & noise)
    # Initial heuristic controller: textbook uniform MF partition (a_E=0.25, b_E=0.50,
    # a_EC=2.0, b_EC=4.0, K_u=22.0) vs. Bayesian MCMC posterior mean.
    init_ctrl = (0.25, 0.50, 2.00, 4.00, 22.0)
    opt_ctrl = (float(mcmc["mean"][0]), 0.50, float(mcmc["mean"][1]), float(mcmc["mean"][2]), float(mcmc["mean"][3]))

    sim_init = simulate_closed_loop(init_ctrl, p, noise_seed=7)
    sim_opt = simulate_closed_loop(opt_ctrl, p, noise_seed=7)

    metrics = save_control_comparison(sim_init, sim_opt, assets_dir / "control_comparison.png")
    save_mcmc_diagnostics(mcmc, init_ctrl, assets_dir / "mcmc_diagnostics.png")

    print("\n=== Nonlinear RK4 Closed-Loop Stabilization Benchmark ===")
    print(
        f"Steady-state angular velocity p2p: Initial = {metrics['w_ptp_init']:.4f} rad/s -> "
        f"MCMC Optimized = {metrics['w_ptp_opt']:.4f} rad/s "
        f"(reduction: {metrics['w_red_pct']:.1f}%)"
    )
    print(
        f"Steady-state angle RMSE:          Initial = {metrics['phi_rmse_init']:.4f} rad   -> "
        f"MCMC Optimized = {metrics['phi_rmse_opt']:.4f} rad"
    )
    print(f"Saved figures to: {assets_dir}")


if __name__ == "__main__":
    main()
