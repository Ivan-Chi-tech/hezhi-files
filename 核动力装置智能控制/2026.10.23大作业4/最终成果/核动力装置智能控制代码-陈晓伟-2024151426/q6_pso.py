"""
q6_pso.py —— 第6题：粒子群优化 (PSO) 整定 PID 参数
  决策变量: Kp, Ki, Kd (在经典 PID 参数附近的搜索区间内)
  目标函数: J = (ITAE_跟踪 + ITAE_扰动)·(1 + max(0, σ%-10)/10) + 未收敛罚项
  PSO: 30 个粒子 × 40 代，惯性权重 w 由 0.9 线性递减到 0.4，c1 = c2 = 2
  整个种群用矢量化方式并行仿真 (SGPlant 批量模式 + PID 数组增益)
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from sg_model import POWERS, SGPlant, reference, steam_flow, simulate, metrics, DT, T_END, QE_MAX
from controllers import PID
from q3_pid import PID_GAINS, write_csv
from plot_utils import save, POWER_COLORS

LO = np.array([0.2, 0.1, 0.0])     # 搜索下界 (相对经典 PID 参数的倍数)
HI = np.array([3.0, 5.0, 3.0])     # 搜索上界


def batch_cost(P, K):
    """K: (N,3) 增益矩阵 → 返回 N 个目标函数值"""
    N = K.shape[0]
    plant = SGPlant(P, DT, n_batch=N)
    pid = PID(K[:, 0], K[:, 1], K[:, 2])
    n = int(round(T_END / DT)) + 1
    t = np.arange(n) * DT; r = reference(t); qv = steam_flow(t)
    itae = np.zeros(N); ymax = np.full(N, -np.inf); e_end = np.zeros((2, N))
    for k in range(n):
        y = plant.output()
        e = r[k] - y
        u_fb = pid.step(r[k], y)
        u = np.clip(u_fb + qv[k], -QE_MAX, QE_MAX)
        pid.saturated(u - qv[k])
        plant.step(u, qv[k])
        tt = t[k] - 100 if t[k] < 1000 else t[k] - 1000      # 每个事件后重新计时
        if t[k] >= 100: itae += tt * np.abs(e) * DT
        if 100 <= t[k] < 1000: ymax = np.maximum(ymax, y)
        if abs(t[k] - 999.5) < 1e-9: e_end[0] = np.abs(e)
    e_end[1] = np.abs(e)
    os_pct = np.maximum(0, ymax - 100)
    J = itae * (1 + np.maximum(0, os_pct - 10) / 10)
    J += 1e8 * ((e_end[0] > 5) | (e_end[1] > 5))            # 未进入 ±5 mm 误差带
    return J


def pso(P, n_particles=30, n_iter=40, seed=0):
    rng = np.random.default_rng(seed)
    base = np.array(PID_GAINS[P])
    lo, hi = LO * base, HI * base
    x = rng.uniform(0, 1, (n_particles, 3)); x[0] = (1 - LO) / (HI - LO)    # 第一个粒子放在经典 PID 处
    v = rng.uniform(-0.1, 0.1, (n_particles, 3))
    J = batch_cost(P, lo + x * (hi - lo))
    pbest, pJ = x.copy(), J.copy()
    g = np.argmin(J); gbest, gJ = x[g].copy(), J[g]
    hist = [gJ]
    for it in range(n_iter):
        w = 0.9 - 0.5 * it / (n_iter - 1)
        r1, r2 = rng.uniform(size=(2, n_particles, 3))
        v = w * v + 2 * r1 * (pbest - x) + 2 * r2 * (gbest - x)
        v = np.clip(v, -0.2, 0.2)
        x = np.clip(x + v, 0, 1)
        J = batch_cost(P, lo + x * (hi - lo))
        imp = J < pJ; pbest[imp], pJ[imp] = x[imp], J[imp]
        if pJ.min() < gJ:
            g = np.argmin(pJ); gbest, gJ = pbest[g].copy(), pJ[g]
        hist.append(gJ)
    return lo + gbest * (hi - lo), np.array(hist)


def main():
    gains, rows = {}, []
    fig_c, axc = plt.subplots(figsize=(8, 4))
    fig, ax = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
    for a, P in zip(ax, POWERS):
        K, hist = pso(P)
        gains[P] = [float(k) for k in K]
        axc.semilogy(hist / hist[0], color=POWER_COLORS[P], label=P)
        for name, c, ls in [("经典PID", PID(*PID_GAINS[P]), ":"), ("PSO优化PID", PID(*K), "-")]:
            res = simulate(P, c); m = metrics(res); rows.append((name, P, m))
            a.plot(res["t"], res["y"], ls, lw=1.4, label=name)
            if name == "PSO优化PID": np.savez(f"results/sim_PSOPID_{P}.npz", **res)
        a.plot(res["t"], res["r"], "k", lw=0.6, alpha=0.5)
        a.set(title=f"{P}   PSO: Kp={K[0]:.3g}, Ki={K[1]:.3g}, Kd={K[2]:.3g}", ylabel="y / mm")
        a.legend(fontsize=8, loc="lower right")
        print(P, "PSO gains", np.round(K, 5), "J0=%.4g → J*=%.4g" % (hist[0], hist[-1]))
    ax[-1].set_xlabel("t / s")
    save(fig, "q6_pso_5powers")
    axc.set(title="PSO 收敛曲线 (最优目标值 / 初始最优值)", xlabel="迭代次数", ylabel="J*/J*(0)"); axc.legend()
    save(fig_c, "q6_pso_convergence")
    json.dump(gains, open("results/pso_gains.json", "w"), indent=1)
    write_csv(rows, "results/q6_pso_metrics.csv")
    for r in rows:
        print(r[0], r[1], {k: round(float(v), 1) for k, v in r[2].items()})


if __name__ == "__main__":
    main()
