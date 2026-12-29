"""
q2_analysis.py —— 第2题：5 个功率点的时域分析与逆动力学(虚假水位)特性
  (a) 给水流量阶跃 Δqe = +10 kg/s  → 水位先降后升 ("冷水效应"引起的收缩)
  (b) 蒸汽流量阶跃 Δqv = +10 kg/s  → 水位先升后降 ("膨胀"引起的虚假水位)
  (c) 10%FP 下响应分量分解，说明逆响应成因
"""
import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
from sg_model import POWERS, PARAMS, transfer_functions
from plot_utils import save, POWER_COLORS

STEP = 10.0
T = np.arange(0, 400.5, 0.5)


def inverse_features(t, y, sign):
    """sign=-1: 给水阶跃(找最低点)；sign=+1: 蒸汽阶跃(找最高点)
       返回: 逆向峰值、峰值时刻、逆响应持续时间(响应回到 0 的时刻)"""
    k = np.argmin(sign * -y) if sign > 0 else np.argmin(y)
    peak = y[k]
    after = np.where(sign * y[k:] <= 0)[0] if sign > 0 else np.where(y[k:] >= 0)[0]
    t0 = t[k + after[0]] if len(after) else np.nan
    if (sign > 0 and peak <= 1e-9) or (sign < 0 and peak >= -1e-9):
        return 0.0, np.nan, 0.0
    return peak, t[k], t0


def main():
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    rows = []
    for P in POWERS:
        (nqe, dqe), (nqv, dqv) = transfer_functions(PARAMS[P])
        _, yqe = signal.step((STEP * nqe, dqe), T=T)
        _, yqv = signal.step((STEP * nqv, dqv), T=T)
        ax[0].plot(T, yqe, color=POWER_COLORS[P], label=P)
        ax[1].plot(T, yqv, color=POWER_COLORS[P], label=P)
        p = PARAMS[P]
        kmin = np.argmin(yqe)
        dip = min(0.0, yqe[kmin])                  # 实际下降深度
        theta = p["G3"] / p["G1"]                  # 等效逆响应滞后 θ = G3/G1 (渐近线与时间轴交点)
        shrink = -STEP * p["G3"]                   # 收缩分量幅值
        f2 = inverse_features(T, yqv, +1)
        rows.append((P, dip, shrink, theta, *f2))
    ax[0].set(title=f"给水流量阶跃 Δqe = +{STEP:.0f} kg/s 的水位响应", xlabel="t / s", ylabel="水位变化 Δy / mm",
              ylim=(-15, 40))
    ax[1].set(title=f"蒸汽流量阶跃 Δqv = +{STEP:.0f} kg/s 的水位响应", xlabel="t / s", ylabel="水位变化 Δy / mm",
              ylim=(-40, 30))
    for P in POWERS:                               # 给水响应的渐近线 G1·Δ·(t-θ)
        p = PARAMS[P]; th = p["G3"] / p["G1"]
        ax[0].plot(T, STEP * p["G1"] * (T - th), ":", color=POWER_COLORS[P], lw=0.9)
    ax[0].text(250, -12, "虚线: 渐近线 G1·Δqe·(t-θ)", fontsize=8)
    for a in ax: a.axhline(0, color="k", lw=0.8); a.legend()
    save(fig, "q2_open_loop_step")

    # ---- 分量分解 (10%FP)
    p = PARAMS["10%FP"]
    G1, G2, G3, t0, tau, xi, b = (p[k] for k in ("G1", "G2", "G3", "tau0", "tau", "xi", "beta"))
    integ = STEP * G1 * T
    _, lag2 = signal.step((-STEP * G3 * np.array([b * tau, 1]), [tau**2, 2 * xi * tau, 1]), T=T)
    _, lag1 = signal.step(([STEP * G2], [t0, 1]), T=T)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(T, integ, "--", label="积分环节 G1/s (质量平衡)")
    ax[0].plot(T, lag2, "--", label="-G3(1+βτs)/(τ²s²+2ξτs+1) (冷水收缩)")
    ax[0].plot(T, integ + lag2, "k", lw=2, label="总响应")
    ax[0].set(title="10%FP 给水阶跃响应分解", xlabel="t / s", ylabel="Δy / mm", xlim=(0, 300), ylim=(-15, 40))
    ax[1].plot(T, -integ, "--", label="-G1/s (质量亏损)")
    ax[1].plot(T, lag1, "--", label="G2/(1+τ0 s) (汽泡膨胀)")
    ax[1].plot(T, -integ + lag1, "k", lw=2, label="总响应")
    ax[1].set(title="10%FP 蒸汽阶跃响应分解", xlabel="t / s", ylabel="Δy / mm", xlim=(0, 300), ylim=(-40, 30))
    for a in ax: a.axhline(0, color="k", lw=0.8); a.legend(fontsize=8)
    save(fig, "q2_decomposition_10FP")

    # ---- 零极点图
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for P in POWERS:
        (nqe, dqe), (nqv, dqv) = transfer_functions(PARAMS[P])
        for a, (n, d) in zip(ax, [(nqe, dqe), (nqv, dqv)]):
            z, pz = np.roots(n), np.roots(d)
            a.plot(z.real, z.imag, "o", mfc="none", color=POWER_COLORS[P], ms=8, label=f"{P} 零点")
            a.plot(pz.real, pz.imag, "x", color=POWER_COLORS[P], ms=8)
    ax[0].set(title="Gqe(s) 零极点分布 (o 零点, x 极点)", xlabel="Re", ylabel="Im")
    ax[1].set(title="Gqv(s) 零极点分布 (o 零点, x 极点)", xlabel="Re", ylabel="Im")
    for a in ax: a.axvline(0, color="k", lw=0.8); a.legend(fontsize=7, ncol=2)
    save(fig, "q2_pzmap")

    hdr = "功率点,给水阶跃水位实际最大下降(mm),冷水收缩分量幅值(mm),等效逆响应滞后θ=G3/G1(s),蒸汽阶跃虚假水位峰值(mm),峰值时刻(s),虚假水位持续时间(s)"
    with open("results/q2_inverse_response.csv", "w", encoding="utf-8-sig") as f:
        f.write(hdr + "\n")
        for r in rows:
            f.write(r[0] + "," + ",".join(f"{v:.2f}" for v in r[1:]) + "\n")
    print(open("results/q2_inverse_response.csv", encoding="utf-8-sig").read())


if __name__ == "__main__":
    main()
