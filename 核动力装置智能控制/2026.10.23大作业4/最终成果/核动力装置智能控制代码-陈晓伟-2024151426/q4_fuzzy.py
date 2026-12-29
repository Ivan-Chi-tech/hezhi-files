"""
q4_fuzzy.py —— 第4题：模糊控制器 + 模糊自整定 PID 控制器
  (1) 模糊控制器: 二维 Mamdani 增量式模糊 PI，E/EC/U 各 7 个语言值，查询表法实现
  (2) 模糊自整定 PID: 以 e、ec 为输入，在线推理 ΔKp/ΔKi/ΔKd 修正 PID 参数
"""
import numpy as np
import matplotlib.pyplot as plt
from sg_model import POWERS, simulate, metrics
from controllers import FuzzyTable, RULE_DU, RULE_KP, RULE_KI, RULE_KD, LABELS
from designs import build, _DP
from q3_pid import write_csv
from plot_utils import save, POWER_COLORS


def rule_text(R):
    return "\n".join(" ".join(f"{LABELS[v + 3]:>3s}" for v in row) for row in R)


def main():
    # ---- 隶属函数
    x = np.linspace(-6, 6, 400)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for c, lab in zip(range(-6, 7, 2), LABELS):
        ax.plot(x, FuzzyTable.mf(x, c), label=lab)
    ax.set(title="E、EC、U 的隶属函数 (论域 [-6, 6])", xlabel="量化论域", ylabel="隶属度 μ")
    ax.legend(ncol=7, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    save(fig, "q4_membership")

    # ---- 控制曲面
    fig = plt.figure(figsize=(13, 3.8))
    E, EC = np.meshgrid(np.arange(-6, 7), np.arange(-6, 7), indexing="ij")
    for k, (R, ttl) in enumerate([(RULE_DU, "模糊控制器 Δu"), (RULE_KP, "ΔKp"), (RULE_KI, "ΔKi"), (RULE_KD, "ΔKd")]):
        a = fig.add_subplot(1, 4, k + 1, projection="3d")
        a.plot_surface(E, EC, FuzzyTable(R).table, cmap="viridis", edgecolor="none")
        a.set(title=ttl + " 推理曲面", xlabel="E", ylabel="EC"); a.view_init(28, -130)
    save(fig, "q4_surfaces")
    txt = ["模糊控制规则表 Δu (行: E=NB..PB, 列: EC=NB..PB)", rule_text(RULE_DU), "",
           "ΔKp 规则表", rule_text(RULE_KP), "", "ΔKi 规则表", rule_text(RULE_KI), "",
           "ΔKd 规则表", rule_text(RULE_KD)]
    open("results/q4_rule_tables.txt", "w", encoding="utf-8").write("\n".join(txt))

    # ---- 5 个功率点仿真
    rows = []
    fig, ax = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
    for a, P in zip(ax, POWERS):
        for name, ls, lab in [("PID", ":", "经典PID"), ("FuzzyPI", "--", "模糊控制"), ("FuzzyPID", "-", "模糊自整定PID")]:
            c = build(name, P); res = simulate(P, c); m = metrics(res)
            rows.append((lab, P, m)); np.savez(f"results/sim_{name}_{P}.npz", **res)
            a.plot(res["t"], res["y"], ls, lw=1.4, label=lab)
            if name == "FuzzyPID" and P == "10%FP":
                gains = np.array(c.log)
        a.plot(res["t"], res["r"], "k", lw=0.6, alpha=0.5)
        a.set(ylabel="y / mm", title=P); a.legend(ncol=3, fontsize=8, loc="lower right")
    ax[-1].set_xlabel("t / s")
    save(fig, "q4_fuzzy_5powers")
    write_csv(rows, "results/q4_fuzzy_metrics.csv")

    # ---- 模糊自整定 PID 参数在线变化 (10%FP)
    t = np.arange(len(gains)) * 0.5
    fig, ax = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for a, k, lab in zip(ax, range(3), ["Kp", "Ki", "Kd"]):
        a.plot(t, gains[:, k]); a.set_ylabel(lab)
    ax[0].set_title("10%FP 模糊自整定 PID 参数在线调整过程"); ax[-1].set_xlabel("t / s")
    save(fig, "q4_fuzzypid_gains")
    for r in rows:
        print(r[0], r[1], {k: round(float(v), 1) for k, v in r[2].items()})
    print({P: _DP[P]["FuzzyPI"] for P in POWERS}); print({P: _DP[P]["FuzzyPID"] for P in POWERS})


if __name__ == "__main__":
    main()
