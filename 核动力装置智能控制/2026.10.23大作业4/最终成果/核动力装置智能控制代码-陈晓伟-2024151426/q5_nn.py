"""
q5_nn.py —— 第5题：两种神经网络控制器
  (1) 单神经元自适应 PID (改进的有监督 Hebb 学习)
  (2) BP 神经网络 PID (4-5-3 网络在线整定 Kp/Ki/Kd)
"""
import numpy as np
import matplotlib.pyplot as plt
from sg_model import POWERS, simulate, metrics, DT
from designs import build, _DP
from q3_pid import write_csv
from plot_utils import save


def main():
    rows, logs = [], {}
    fig, ax = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
    for a, P in zip(ax, POWERS):
        for name, ls, lab in [("PID", ":", "经典PID"), ("SNPID", "--", "单神经元PID"), ("BPPID", "-", "BP神经网络PID")]:
            c = build(name, P); res = simulate(P, c); m = metrics(res)
            rows.append((lab, P, m)); np.savez(f"results/sim_{name}_{P}.npz", **res)
            a.plot(res["t"], res["y"], ls, lw=1.4, label=lab)
            if name != "PID":
                logs[(name, P)] = np.array(c.log)
        a.plot(res["t"], res["r"], "k", lw=0.6, alpha=0.5)
        a.set(ylabel="y / mm", title=P); a.legend(ncol=3, fontsize=8, loc="lower right")
    ax[-1].set_xlabel("t / s")
    save(fig, "q5_nn_5powers")
    write_csv(rows, "results/q5_nn_metrics.csv")

    # ---- 学习过程中等效 PID 参数变化 (20%FP)
    fig, ax = plt.subplots(3, 2, figsize=(12, 6.5), sharex=True)
    for j, name in enumerate(["SNPID", "BPPID"]):
        g = logs[(name, "20%FP")]; t = np.arange(len(g)) * DT
        for k, lab in enumerate(["Kp", "Ki", "Kd"]):
            ax[k, j].plot(t, g[:, k]); ax[k, j].set_ylabel(lab)
        ax[0, j].set_title(("单神经元PID" if name == "SNPID" else "BP神经网络PID") + " 等效参数在线调整 (20%FP)")
        ax[-1, j].set_xlabel("t / s")
    save(fig, "q5_nn_gains")
    for r in rows:
        print(r[0], r[1], {k: round(float(v), 1) for k, v in r[2].items()})
    print({P: (_DP[P]["SNPID"]["eta"], _DP[P]["BPPID"]["eta"]) for P in POWERS})


if __name__ == "__main__":
    main()
