"""
q3_pid.py —— 第3题：经典 PID 水位控制 (三冲量: 水位 PID + 蒸汽流量前馈)
  输入: yr(t) = 100 mm (t ≥ 100 s)；qv(t) = 30 kg/s (t ≥ 1000 s)
  PID 参数整定：以 SIMC 规则(积分+逆响应对象近似为 G1·e^{-θs}/s, θ = G3/G1)
               得到初值，再经试凑微调(超调 ≤ 10%，ITAE 尽量小)，各功率点分别整定(增益调度)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sg_model import POWERS, PARAMS, simulate, metrics
from controllers import PID
from plot_utils import save, POWER_COLORS

# 各功率点 PID 参数 (Kp, Ki, Kd)，u = Kp·e + Ki∫e dt - Kd·dy/dt
PID_GAINS = {
    "10%FP":  (0.75, 5.0e-4, 24.0),
    "20%FP":  (1.00, 1.3e-3, 16.0),
    "30%FP":  (1.40, 2.7e-3, 16.0),
    "50%FP":  (2.50, 8.0e-3, 25.0),
    "100%FP": (5.00, 6.0e-2, 20.0),
}

METRIC_KEYS = ["逆响应下冲(mm)", "超调量(%)", "上升时间(s)", "调节时间(s)", "IAE_跟踪", "ITAE_跟踪",
               "扰动最大偏差(mm)", "扰动恢复时间(s)", "IAE_扰动", "ITAE_扰动"]


def write_csv(rows, path):
    """rows: list of (控制器, 功率点, metrics dict)"""
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("控制器,功率点," + ",".join(METRIC_KEYS) + "\n")
        for name, P, m in rows:
            f.write(f"{name},{P}," + ",".join(f"{m[k]:.4g}" for k in METRIC_KEYS) + "\n")


def draw_block_diagram():
    """绘制三冲量 PID 控制系统结构图 (对应 Simulink 仿真结构)"""
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")

    def box(x, y, w, h, txt, fc="#e8f0fe"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec="k"))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9)

    def circ(x, y, signs):
        ax.add_patch(plt.Circle((x, y), 0.18, fc="w", ec="k"))
        for dx, dy, s in signs:
            ax.text(x + dx, y + dy, s, fontsize=9, ha="center", va="center")

    def arr(x1, y1, x2, y2, txt=None, tx=0, ty=0.15):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.1))
        if txt: ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, txt, fontsize=9, ha="center")

    def line(xs, ys):
        ax.plot(xs, ys, "k", lw=1.1)

    y0 = 2.0
    ax.text(0.15, y0 + 0.25, "yr(t)\n阶跃 100 mm", fontsize=9)
    arr(0.2, y0, 1.3, y0)
    circ(1.5, y0, [(-0.3, 0.25, "+"), (0.25, -0.35, "−")])
    arr(1.68, y0, 2.4, y0, "e")
    box(2.4, y0 - 0.45, 1.8, 0.9, "PID / 智能控制器\n(各功率点参数)", "#fff3cd")
    arr(4.2, y0, 4.9, y0, "u_fb")
    circ(5.1, y0, [(-0.3, 0.25, "+"), (0.25, 0.35, "+")])
    arr(5.28, y0, 5.9, y0)
    box(5.9, y0 - 0.4, 1.2, 0.8, "限幅\n±200 kg/s")
    arr(7.1, y0, 7.8, y0, "qe")
    box(7.8, y0 - 0.5, 2.2, 1.0, "Gqe(s)=G1/s\n−G3(1+βτs)/(τ²s²+2ξτs+1)")
    arr(10.0, y0, 10.6, y0)
    circ(10.8, y0, [(-0.3, 0.25, "+"), (0.25, 0.35, "+")])
    arr(10.98, y0, 11.8, y0, "y(t)")
    # 扰动通道
    ax.text(5.6, 4.55, "qv(t): 1000 s 阶跃 30 kg/s", fontsize=9)
    line([7.0, 7.0], [4.4, 3.8]); line([5.1, 7.0], [3.8, 3.8])
    arr(7.0, 3.8, 7.9, 3.8)
    box(7.9, 3.4, 2.0, 0.8, "Gqv(s)=−G1/s\n+G2/(1+τ0 s)", "#fde2e2")
    line([9.9, 10.8], [3.8, 3.8])
    arr(10.8, 3.8, 10.8, y0 + 0.18)
    arr(5.1, 3.8, 5.1, y0 + 0.18)
    ax.text(4.0, 3.0, "蒸汽流量前馈\n(三冲量)", fontsize=8, color="#b00")
    # 反馈
    line([11.4, 11.4], [y0, 0.6]); line([11.4, 1.5], [0.6, 0.6])
    arr(1.5, 0.6, 1.5, y0 - 0.18)
    ax.text(6.0, 0.35, "水位测量反馈", fontsize=9)
    ax.set_title("SG 水位三冲量控制系统仿真结构图 (与 Simulink 模型结构一一对应)", fontsize=11)
    save(fig, "q3_block_diagram")


def main():
    draw_block_diagram()

    # ---- 控制策略比较：单冲量 (纯水位反馈) vs 三冲量 (加蒸汽流量前馈)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, P in zip(ax, ["10%FP", "50%FP"]):
        for ff, ls, lab in [(False, "--", "单冲量 (水位 PID)"), (True, "-", "三冲量 (PID + 蒸汽前馈)")]:
            r = simulate(P, PID(*PID_GAINS[P]), feedforward=ff)
            a.plot(r["t"], r["y"], ls, label=lab)
        a.plot(r["t"], r["r"], "k:", lw=1, label="设定值")
        a.set(title=f"{P} 控制策略比较", xlabel="t / s", ylabel="水位 y / mm"); a.legend()
    save(fig, "q3_strategy_compare")

    # ---- 五个功率点 PID 仿真
    rows = []
    fig, ax = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    for P in POWERS:
        res = simulate(P, PID(*PID_GAINS[P]))
        m = metrics(res); rows.append(("PID", P, m))
        ax[0].plot(res["t"], res["y"], color=POWER_COLORS[P], label=P)
        ax[1].plot(res["t"], res["qe"], color=POWER_COLORS[P], label=P)
        np.savez(f"results/sim_PID_{P}.npz", **res)
    ax[0].plot(res["t"], res["r"], "k:", label="设定值")
    ax[0].set(title="经典 PID (三冲量) 在 5 个功率点的水位响应", ylabel="水位 y / mm"); ax[0].legend(ncol=3)
    ax[1].plot(res["t"], res["qv"], "k:", label="蒸汽流量 qv")
    ax[1].set(title="给水流量", xlabel="t / s", ylabel="给水流量 qe / (kg/s)"); ax[1].legend(ncol=3)
    save(fig, "q3_pid_5powers")
    write_csv(rows, "results/q3_pid_metrics.csv")
    for _, P, m in rows:
        print(P, PID_GAINS[P], {k: round(float(v), 1) for k, v in m.items()})

    # 单冲量与三冲量的指标
    srows = []
    for P in POWERS:
        for ff, name in [(False, "单冲量PID"), (True, "三冲量PID")]:
            srows.append((name, P, metrics(simulate(P, PID(*PID_GAINS[P]), feedforward=ff))))
    write_csv(srows, "results/q3_strategy_metrics.csv")


if __name__ == "__main__":
    main()
