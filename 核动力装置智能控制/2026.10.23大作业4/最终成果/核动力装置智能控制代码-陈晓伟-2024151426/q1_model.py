"""
q1_model.py —— 第1题：建立 5 个功率点的传递函数模型
  Gqe(s) = Y(s)/Qe(s) = G1/s - G3(1+βτs)/(τ²s²+2ξτs+1)
  Gqv(s) = Y(s)/Qv(s) = -G1/s + G2/(1+τ0 s)
"""
import numpy as np
from scipy import signal
from sg_model import POWERS, PARAMS, transfer_functions, state_space


def poly_str(c, var="s"):
    c = np.trim_zeros(np.asarray(c, float), "f")
    n = len(c) - 1; terms = []
    for i, a in enumerate(c):
        p = n - i
        if abs(a) < 1e-12: continue
        mon = "" if p == 0 else (var if p == 1 else f"{var}^{p}")
        terms.append(f"{a:+.5g}{('·' + mon) if mon else ''}")
    return " ".join(terms).lstrip("+")


def main():
    lines = []
    for P in POWERS:
        (nqe, dqe), (nqv, dqv) = transfer_functions(PARAMS[P])
        zq = np.roots(nqe); pq = np.roots(dqe)
        # 校验：传递函数与状态空间模型一致
        A, B, C, D = state_space(PARAMS[P])
        t = np.linspace(0, 300, 601)
        _, y_tf = signal.step((nqe, dqe), T=t)
        _, y_ss = signal.step((A, B[:, [0]], C, D[:, [0]]), T=t)
        err = np.max(np.abs(y_tf - y_ss))
        lines += [f"===== {P}  参数: {PARAMS[P]}",
                  f"Gqe(s) = ({poly_str(nqe)}) / ({poly_str(dqe)})",
                  f"   零点: {np.round(zq, 4)}   极点: {np.round(pq, 4)}",
                  f"Gqv(s) = ({poly_str(nqv)}) / ({poly_str(dqv)})",
                  f"   零点: {np.round(np.roots(nqv), 4)}   极点: {np.round(np.roots(dqv), 4)}",
                  f"   右半平面零点(非最小相位): {[round(z.real, 4) for z in zq if z.real > 0]}",
                  f"   [校验] TF 与状态空间阶跃响应最大偏差 = {err:.2e}", ""]
    txt = "\n".join(lines)
    print(txt)
    open("results/q1_transfer_functions.txt", "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
