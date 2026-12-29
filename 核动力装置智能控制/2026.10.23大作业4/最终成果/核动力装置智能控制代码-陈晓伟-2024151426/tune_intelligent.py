"""
tune_intelligent.py —— 智能控制器设计参数的离线整定 (网格搜索)
  模糊 PI      : 量化因子 Ke = 6/Emax, Kec = 6/ECmax, 比例因子 Ku = g·Kp·dt/Kec
  模糊自整定PID: Ke, Kec, 修正系数 α
  单神经元PID  : 学习率 ηI, ηP, ηD
  BP-PID       : 学习率 η
评价指标 J = (ITAE_跟踪 + ITAE_扰动)·(1 + max(0, σ%-10)/10)
  —— 超调超过 10% 时按比例罚函数加重；在仿真时间内未进入 ±5 mm 误差带视为不可行
结果写入 design_params.json，供 q4/q5/q7 使用
"""
import json, itertools
import numpy as np
from sg_model import POWERS, simulate, metrics, DT
from controllers import FuzzyPI, FuzzyPID, SingleNeuronPID, BPNNPID
from q3_pid import PID_GAINS


def cost(ctrl, P):
    m = metrics(simulate(P, ctrl))
    if np.isnan(m["调节时间(s)"]) or np.isnan(m["扰动恢复时间(s)"]):
        return np.inf
    return (m["ITAE_跟踪"] + m["ITAE_扰动"]) * (1 + max(0.0, m["超调量(%)"] - 10) / 10)


def best_of(builder, grid, P):
    best = (np.inf, None)
    for g in itertools.product(*grid):
        J = cost(builder(*g), P)
        if J < best[0]:
            best = (J, g)
    return best


def main():
    out = {}
    for P in POWERS:
        Kp, Ki, Kd = PID_GAINS[P]
        res = {}
        # ---- 模糊 PI
        def fz(Emax, ECmax, g):
            Kec = 6 / ECmax
            return FuzzyPI(Ke=6 / Emax, Kec=Kec, Ku=g * Kp * DT / Kec)
        J, g = best_of(fz, [[5, 10, 20, 50, 100], [0.25, 0.5, 1, 2], [1, 1.5, 2, 3]], P)
        res["FuzzyPI"] = dict(Emax=g[0], ECmax=g[1], g=g[2], J=J)
        # ---- 模糊自整定 PID
        def fp(Emax, ECmax, a):
            return FuzzyPID(Kp, Ki, Kd, Ke=6 / Emax, Kec=6 / ECmax, alpha=(a, a, a))
        J, g = best_of(fp, [[20, 50, 100, 200], [0.25, 0.5, 1, 2], [0.2, 0.4, 0.6, 0.9]], P)
        res["FuzzyPID"] = dict(Emax=g[0], ECmax=g[1], alpha=g[2], J=J)
        # ---- 单神经元 PID
        J, g = best_of(lambda a, b, c: SingleNeuronPID(Kp, Ki, Kd, eta=(a, b, c)),
                       [[0, 0.5, 2, 5], [0, 2, 5, 20, 50], [0, 2, 10]], P)
        res["SNPID"] = dict(eta=list(g), J=J)
        # ---- BP 神经网络 PID
        J, g = best_of(lambda e: BPNNPID(Kp, Ki, Kd, eta=e), [[0.02, 0.05, 0.1, 0.2, 0.3, 0.5]], P)
        res["BPPID"] = dict(eta=g[0], J=J)
        out[P] = res
        print(P, json.dumps(res, ensure_ascii=False))
    json.dump(out, open("design_params.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
