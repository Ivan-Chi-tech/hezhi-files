"""
sg_model.py  ——  CPR1000 蒸汽发生器(SG)水位简化模型、仿真引擎与性能指标

模型 (式 1):
    y(s) = G1/s·(qe - qv) + G2/(1+τ0 s)·qv - G3·(1+βτs)/(τ²s²+2ξτs+1)·qe
    qe: 给水流量 (kg/s)   qv: 蒸汽流量 (kg/s)   y: 水位 (mm)
"""
import numpy as np
from scipy.signal import cont2discrete, lti, TransferFunction

# ------------------------------------------------------------------ 参数表
POWERS = ["10%FP", "20%FP", "30%FP", "50%FP", "100%FP"]
PARAMS = {  #        G1     G2    G3    tau0  tau   xi    beta
    "10%FP":  dict(G1=0.017, G2=2.5,  G3=1.05, tau0=15,  tau=16,   xi=0.87, beta=-0.22),
    "20%FP":  dict(G1=0.019, G2=2.0,  G3=0.61, tau0=13,  tau=13.6, xi=0.66, beta=-0.15),
    "30%FP":  dict(G1=0.019, G2=1.51, G3=0.42, tau0=10,  tau=11.2, xi=0.66, beta=-0.16),
    "50%FP":  dict(G1=0.020, G2=1.08, G3=0.24, tau0=7.3, tau=10.7, xi=0.51, beta=0.0001),
    "100%FP": dict(G1=0.020, G2=0.7,  G3=0.08, tau0=7,   tau=11,   xi=0.41, beta=0.44),
}

# ------------------------------------------------------------------ 仿真设置
DT = 0.5            # 采样/仿真步长 (s)，被控对象采用 ZOH 精确离散化
T_END = 1800.0      # 仿真时长 (s)
QE_MAX = 200.0      # 给水流量增量的限幅 (kg/s)，模拟给水调节阀能力


def transfer_functions(p):
    """返回 (Gqe, Gqv) 两个 SISO 传递函数 (num, den) —— 用于第1问"""
    G1, G2, G3, t0, t, xi, b = (p[k] for k in ("G1", "G2", "G3", "tau0", "tau", "xi", "beta"))
    # Gqe = G1/s - G3(1+βτs)/(τ²s²+2ξτs+1)
    d2 = np.array([t**2, 2 * xi * t, 1.0])
    num_qe = np.polysub(G1 * d2, np.polymul([1, 0], G3 * np.array([b * t, 1.0])))
    den_qe = np.polymul([1, 0], d2)
    # Gqv = -G1/s + G2/(1+τ0 s)
    num_qv = np.polyadd(-G1 * np.array([t0, 1.0]), [G2, 0.0])
    den_qv = np.polymul([1, 0], [t0, 1.0])
    return (num_qe, den_qe), (num_qv, den_qv)


def state_space(p):
    """连续状态空间 (4 阶)，输入 u=[qe, qv]，输出 y
       x1: 积分环节   x2: G2/(1+τ0 s) 环节   x3,x4: 二阶逆响应环节(可控标准型)"""
    G1, G2, G3, t0, t, xi, b = (p[k] for k in ("G1", "G2", "G3", "tau0", "tau", "xi", "beta"))
    A = np.array([[0, 0, 0, 0],
                  [0, -1 / t0, 0, 0],
                  [0, 0, 0, 1],
                  [0, 0, -1 / t**2, -2 * xi / t]])
    B = np.array([[G1, -G1],
                  [0, G2 / t0],
                  [0, 0],
                  [1 / t**2, 0]])
    C = np.array([[1, 1, -G3, -G3 * b * t]])
    D = np.zeros((1, 2))
    return A, B, C, D


class SGPlant:
    """ZOH 离散化后的 SG 对象，支持批量并行（用于 PSO 种群并行仿真）"""

    def __init__(self, power, dt=DT, n_batch=1):
        A, B, C, D = state_space(PARAMS[power])
        Ad, Bd, Cd, _, _ = cont2discrete((A, B, C, D), dt, method="zoh")
        self.Ad, self.Bd, self.Cd = Ad, Bd, Cd.ravel()
        self.x = np.zeros((n_batch, 4))

    def output(self):
        return self.x @ self.Cd          # shape (n_batch,)

    def step(self, qe, qv):
        u = np.column_stack([np.broadcast_to(qe, self.x.shape[0]),
                             np.broadcast_to(qv, self.x.shape[0])])
        self.x = self.x @ self.Ad.T + u @ self.Bd.T
        return self.output()


def reference(t):
    """水位设定值: 100 s 时阶跃 100 mm"""
    return np.where(t >= 100.0, 100.0, 0.0)


def steam_flow(t):
    """蒸汽流量扰动: 1000 s 时阶跃 30 kg/s"""
    return np.where(t >= 1000.0, 30.0, 0.0)


def simulate(power, controller, feedforward=True, dt=DT, t_end=T_END):
    """闭环仿真。controller.step(r, y) -> 给水流量指令(反馈部分)
       feedforward=True 为三冲量控制: qe = u_fb + qv (蒸汽流量前馈)
       返回 dict(t, r, y, qe, qv)"""
    plant = SGPlant(power, dt)
    controller.reset()
    n = int(round(t_end / dt)) + 1
    t = np.arange(n) * dt
    r, qv = reference(t), steam_flow(t)
    y = np.zeros(n); qe = np.zeros(n)
    for k in range(n):
        y[k] = plant.output()[0]
        u_fb = controller.step(r[k], y[k])
        u = u_fb + (qv[k] if feedforward else 0.0)
        u = float(np.clip(u, -QE_MAX, QE_MAX))
        controller.saturated(u - (qv[k] if feedforward else 0.0))  # 抗积分饱和回传
        qe[k] = u
        plant.step(u, qv[k])
    return dict(t=t, r=r, y=y, qe=qe, qv=qv)


# ------------------------------------------------------------------ 性能指标
def metrics(res, band=5.0):
    """band: 稳态误差带 (mm)，默认 ±5 mm (=设定值的5%)"""
    t, y, r = res["t"], res["y"], res["r"]
    dt = t[1] - t[0]
    m = {}
    # ---- 设定值跟踪段 100~1000 s
    s = (t >= 100) & (t < 1000)
    ts, ys, es = t[s] - 100, y[s], 100 - y[s]
    m["逆响应下冲(mm)"] = max(0.0, -ys.min())
    m["超调量(%)"] = max(0.0, (ys.max() - 100) / 100 * 100)
    idx = np.where(ys >= 90)[0]
    m["上升时间(s)"] = ts[idx[0]] - ts[np.where(ys >= 10)[0][0]] if len(idx) else np.nan
    out = np.where(np.abs(es) > band)[0]
    m["调节时间(s)"] = ts[out[-1]] + dt if len(out) and out[-1] < len(ts) - 1 else (0.0 if not len(out) else np.nan)
    m["IAE_跟踪"] = np.sum(np.abs(es)) * dt
    m["ITAE_跟踪"] = np.sum(ts * np.abs(es)) * dt
    # ---- 扰动段 1000~1800 s
    s = t >= 1000
    td, ed = t[s] - 1000, y[s] - r[s]
    m["扰动最大偏差(mm)"] = ed[np.argmax(np.abs(ed))]
    out = np.where(np.abs(ed) > band)[0]
    m["扰动恢复时间(s)"] = (td[out[-1]] + dt if out[-1] < len(td) - 1 else np.nan) if len(out) else 0.0
    m["IAE_扰动"] = np.sum(np.abs(ed)) * dt
    m["ITAE_扰动"] = np.sum(td * np.abs(ed)) * dt
    return m
