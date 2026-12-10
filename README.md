# Fuzzy-Bayesian Control for a Nonlinear Inverted Pendulum

An interpretable **2D Mamdani fuzzy stabilization controller** whose membership function parameters are estimated from a compact noisy demonstration dataset via **multi-chain Bayesian Metropolis-Hastings MCMC**, verified on nonlinear first-order cart-pole RK4 dynamics.

> 中文简介：基于本科毕业论文《基于模糊贝叶斯学习的倒立摆控制》（哈尔滨工业大学，2025）核心思想构建的纯 Python 可复现演示仓库。完整实现 **一级倒立摆非线性 RK4 动力学 + 二维 Mamdani 模糊稳摆控制器 + 四链自适应 Metropolis-Hastings MCMC 贝叶斯参数后验估计 + Gelman-Rubin $\hat{R}$ 收敛诊断 + 优化前后闭环抗扰对比**（论文中完整起摆与 Simulink 验证已完成，本仓库聚焦轻量级可复现核心算法）。

---

## Closed-Loop Stabilization Results (Before vs. After Bayesian MCMC)

Under **100% identical** nonlinear plant parameters ($M = 1.0\text{ kg}, m = 0.1\text{ kg}, l = 0.25\text{ m}, g = 9.8\text{ m/s}^2$), identical 50 Hz digital zero-order hold, identical sensor noise, and an external impulse disturbance at $t = 3.0\text{ s}$:

![Closed-Loop Control Comparison](assets/control_comparison.png)

| Controller | Steady-State $\dot{\phi}$ Peak-to-Peak | Steady-State Angle $\phi$ RMSE | Impulse Recovery ($t = 3.0\text{ s}$) |
| :--- | :---: | :---: | :---: |
| **Initial Heuristic Uniform MFs** | `0.9122 rad/s` | `0.0170 rad` | Underdamped ringing |
| **Bayesian MCMC Posterior-Mean MFs** | **`0.1095 rad/s`** (**`-88.0%`**) | **`0.0141 rad`** | Crisp overdamped recovery |

---

## Bayesian MCMC Estimation & Convergence Diagnostics

Using a compact dataset of `180` noisy state-action observations, 4 independent Metropolis-Hastings chains (`5,200` iterations each; `1,200` burn-in with frozen post-burn-in proposal scale for detailed balance) infer the posterior distribution of the triangular membership knots $(a_E, a_{EC}, b_{EC})$, output gain $K_u$, and observation noise $\log \sigma$:

![Bayesian MCMC Diagnostics](assets/mcmc_diagnostics.png)

| Parameter | Posterior Mean | Posterior SD | 95% Credible Interval | Gelman-Rubin $\hat{R}$ |
| :--- | :---: | :---: | :---: | :---: |
| $a_E$ (rad) | `0.4165` | `0.0034` | `[0.4073, 0.4199]` | `1.0039` |
| $a_{EC}$ (rad/s) | `1.1887` | `0.0952` | `[0.9980, 1.3744]` | `1.0805` |
| $b_{EC}$ (rad/s) | `1.9527` | `0.1039` | `[1.7737, 2.1918]` | `1.0092` |
| $K_u$ (N) | `36.8126` | `0.6157` | `[35.5831, 38.0698]` | `1.0053` |
| $\log \sigma$ | `1.2849` | `0.0524` | `[1.1828, 1.3924]` | `1.0004` |

- Mean post-burn-in acceptance rate across 4 chains: **`32.3%`** (all $\hat{R} < 1.1$).
- **Physical interpretation**: Bayesian MCMC automatically tightens the inner angular-velocity membership knot $a_{EC}$ from the heuristic `2.00 rad/s` to `1.19 rad/s`, increasing zero-neighborhood damping without sacrificing rule interpretability.

---

## Quick Start

```bash
pip install -r requirements.txt
python fuzzy_bayesian_pendulum.py
```

Running `python fuzzy_bayesian_pendulum.py` reproduces the exact posterior summary table, $\hat{R}$ diagnostics, nonlinear RK4 closed-loop metrics, and regenerates both PNG figures in `assets/`.

---

## Reference & License

- Method inspired by: Qinxuan Li, *Inverted Pendulum Control Based on Fuzzy Bayesian Learning*, B.Eng. Thesis, Harbin Institute of Technology (HIT), 2025.
- MIT License — see [LICENSE](LICENSE).
