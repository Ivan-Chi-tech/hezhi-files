"""
q7_compare.py —— 第7题：多种控制方案的综合比较
  比较对象: 经典PID / 模糊控制 / 模糊自整定PID / 单神经元PID / BP神经网络PID / PSO优化PID
  指标: 跟踪段(100~1000 s) 超调、上升时间、调节时间(±5mm)、IAE、ITAE
        扰动段(1000~1800 s) 最大偏差、恢复时间(±5mm)、IAE、ITAE
"""
import numpy as np
import matplotlib.pyplot as plt
from sg_model import POWERS, simulate, metrics
from designs import build, NAMES
from q3_pid import write_csv, METRIC_KEYS
from plot_utils import save, POWER_COLORS

ORDER = ["PID", "FuzzyPI", "FuzzyPID", "SNPID", "BPPID", "PSOPID"]
STYLE = {"PID": ("k", ":"), "FuzzyPI": ("#1f77b4", "--"), "FuzzyPID": ("#1f77b4", "-"),
         "SNPID": ("#2ca02c", "--"), "BPPID": ("#2ca02c", "-"), "PSOPID": ("#d62728", "-")}


def main():
    rows, M = [], {}
    for P in POWERS:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for name in ORDER:
            res = simulate(P, build(name, P)); m = metrics(res)
            rows.append((NAMES[name], P, m)); M[(name, P)] = m
            c, ls = STYLE[name]
            for a in ax: a.plot(res["t"], res["y"], color=c, ls=ls, lw=1.3, label=NAMES[name])
        for a in ax: a.plot(res["t"], res["r"], color="grey", lw=0.7)
        ax[0].set(xlim=(50, 700), title=f"{P} 设定值跟踪 (100 s 阶跃 100 mm)", xlabel="t / s", ylabel="y / mm")
        ax[1].set(xlim=(950, 1500), title=f"{P} 蒸汽流量扰动 (1000 s 阶跃 30 kg/s)", xlabel="t / s")
        ax[0].legend(fontsize=8, ncol=2)
        save(fig, f"q7_compare_{P}")
    write_csv(rows, "results/q7_all_metrics.csv")

    # ---- 指标柱状图
    keys = ["超调量(%)", "调节时间(s)", "ITAE_跟踪", "扰动最大偏差(mm)", "扰动恢复时间(s)", "ITAE_扰动"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    w = 0.13; x = np.arange(len(POWERS))
    for a, k in zip(ax.ravel(), keys):
        for i, name in enumerate(ORDER):
            vals = [abs(M[(name, P)][k]) for P in POWERS]
            a.bar(x + (i - 2.5) * w, vals, w, label=NAMES[name], color=STYLE[name][0],
                  alpha=0.35 + 0.13 * i if name != "PSOPID" else 0.9, edgecolor="k", lw=0.4,
                  hatch="//" if STYLE[name][1] == "--" else None)
        a.set_xticks(x); a.set_xticklabels(POWERS); a.set_title(k.replace("扰动最大偏差", "|扰动最大偏差|"))
        if k.startswith("ITAE"): a.set_yscale("log")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=9, bbox_to_anchor=(0.5, -0.03))
    save(fig, "q7_metrics_bars")

    # ---- 综合排名: 各功率点 ITAE_跟踪 + ITAE_扰动 相对经典PID的比值
    print("\nITAE总和 / 经典PID")
    for name in ORDER:
        rel = [(M[(name, P)]["ITAE_跟踪"] + M[(name, P)]["ITAE_扰动"]) /
               (M[("PID", P)]["ITAE_跟踪"] + M[("PID", P)]["ITAE_扰动"]) for P in POWERS]
        print(f"{NAMES[name]:10s}", " ".join(f"{r:6.3f}" for r in rel), " 平均 %.3f" % np.mean(rel))
    with open("results/q7_relative_itae.csv", "w", encoding="utf-8-sig") as f:
        f.write("控制器," + ",".join(POWERS) + ",平均\n")
        for name in ORDER:
            rel = [(M[(name, P)]["ITAE_跟踪"] + M[(name, P)]["ITAE_扰动"]) /
                   (M[("PID", P)]["ITAE_跟踪"] + M[("PID", P)]["ITAE_扰动"]) for P in POWERS]
            f.write(NAMES[name] + "," + ",".join(f"{r:.3f}" for r in rel) + f",{np.mean(rel):.3f}\n")


if __name__ == "__main__":
    main()
