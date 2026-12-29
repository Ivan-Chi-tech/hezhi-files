"""
controllers.py —— 各类水位控制器
  PID                    经典 PID (微分先行 + 一阶微分滤波 + 抗积分饱和)
  FuzzyPI                二维 Mamdani 模糊控制器 (增量式, 查询表法)
  FuzzyPID               模糊自整定 PID (在线修正 Kp, Ki, Kd)
  SingleNeuronPID        单神经元自适应 PID (有监督 Hebb 学习)
  BPNNPID                BP 神经网络 PID (4-5-3 网络在线整定 Kp, Ki, Kd)
所有控制器接口一致: reset() / step(r, y) -> u / saturated(u_actual)
dt 为控制周期 (与 sg_model.DT 一致)
"""
import numpy as np
from sg_model import DT, QE_MAX


# ============================================================ 经典 PID
class PID:
    """位置式 PID: u = Kp[e + 1/Ti∫e + Td·d(-y)/dt]，写成并联形式 Kp, Ki, Kd
       微分作用于测量值(避免设定值阶跃引起微分冲击)，带一阶滤波 Td/N
       采用"条件积分"抗饱和；Kp/Ki/Kd 可为数组 —— 用于 PSO 批量仿真"""

    def __init__(self, Kp, Ki, Kd, N=10.0, dt=DT):
        self.Kp, self.Ki, self.Kd = np.asarray(Kp, float), np.asarray(Ki, float), np.asarray(Kd, float)
        self.N, self.dt = N, dt
        self.reset()

    def reset(self):
        shape = np.broadcast(self.Kp, self.Ki, self.Kd).shape
        self.I = np.zeros(shape); self.D = np.zeros(shape)
        self.y1 = None; self._u = np.zeros(shape); self._dI = np.zeros(shape)

    def step(self, r, y):
        e = r - y
        y1 = y if self.y1 is None else self.y1
        Tf = np.where(self.Kp > 0, self.Kd / np.maximum(self.Kp, 1e-9) / self.N, 0.0)
        a = Tf / (Tf + self.dt)
        self.D = a * self.D - self.Kd * (y - y1) / (Tf + self.dt)   # 滤波微分(作用于 -y)
        self._dI = self.Ki * e * self.dt
        self.y1 = y
        self._u = self.Kp * e + self.I + self._dI + self.D
        return self._u

    def saturated(self, u_act):
        # 条件积分：若输出被限幅且积分增量方向会加深饱和，则本步不积分
        sat = np.abs(self._u - u_act) > 1e-9
        push = np.sign(self._dI) == np.sign(self._u - u_act)
        self.I = self.I + np.where(sat & push, 0.0, self._dI)


# ============================================================ 模糊推理引擎
LABELS = ["NB", "NM", "NS", "ZO", "PS", "PM", "PB"]


class FuzzyTable:
    """Mamdani 推理 (min-max 合成, 重心法解模糊) 离线生成 13×13 控制查询表
       论域: E, EC, U 均为 {-6,...,6}; 7 个三角形隶属函数 NB..PB (中心 -6,-4,...,6)
       rule[i][j] ∈ {-3..3} 为 e 第 i 档、ec 第 j 档对应输出档位(-3=NB ... 3=PB)"""
    X = np.arange(-6, 7, dtype=float)

    @staticmethod
    def mf(x, c):
        return np.clip(1 - np.abs(x - c) / 2.0, 0, 1) if abs(c) < 6 else \
            np.clip((x * np.sign(c) - 4) / 2.0, 0, 1)            # 两端为肩形

    def __init__(self, rule):
        self.rule = np.asarray(rule)
        centers = np.arange(-6, 7, 2)
        mu = np.array([[self.mf(x, c) for x in self.X] for c in centers])  # 7×13
        U = self.X
        table = np.zeros((13, 13))
        for a in range(13):
            for b in range(13):
                agg = np.zeros(13)
                for i in range(7):
                    for j in range(7):
                        w = min(mu[i, a], mu[j, b])               # 规则激活度 (min)
                        if w > 0:
                            out = mu[self.rule[i, j] + 3]
                            agg = np.maximum(agg, np.minimum(w, out))  # max 合成
                table[a, b] = np.sum(agg * U) / np.sum(agg)       # 重心法
        self.table = table

    def __call__(self, e, ec):
        """e, ec 为已量化到 [-6, 6] 的连续值，双线性插值查表"""
        e, ec = np.clip(e, -6, 6) + 6, np.clip(ec, -6, 6) + 6
        i, j = min(int(e), 11), min(int(ec), 11)
        fe, fc = e - i, ec - j
        T = self.table
        return ((1 - fe) * (1 - fc) * T[i, j] + fe * (1 - fc) * T[i + 1, j]
                + (1 - fe) * fc * T[i, j + 1] + fe * fc * T[i + 1, j + 1])


def _rule(f):
    return np.array([[int(np.clip(f(i, j), -3, 3)) for j in range(-3, 4)] for i in range(-3, 4)])


# 模糊 PI 控制规则表 (Δu)：e、ec 同为正 → 加大给水；同为负 → 减小给水
RULE_DU = np.array([
    # ec: NB  NM  NS  ZO  PS  PM  PB
    [-3, -3, -2, -2, -1,  0,  0],   # e = NB
    [-3, -3, -2, -1, -1,  0,  1],   # e = NM
    [-2, -2, -2, -1,  0,  1,  1],   # e = NS
    [-2, -2, -1,  0,  1,  2,  2],   # e = ZO
    [-1, -1,  0,  1,  2,  2,  2],   # e = PS
    [-1,  0,  1,  1,  2,  3,  3],   # e = PM
    [ 0,  0,  2,  2,  2,  3,  3],   # e = PB
])

# 模糊自整定 PID 的三张规则表 (按专家经验生成)
#  ΔKp: |e| 大 → Kp 大以加快响应；e·ec>0(偏差在增大) → 增大 Kp；e·ec<0 → 减小 Kp 防超调
RULE_KP = _rule(lambda i, j: abs(i) - 1 + (np.sign(i * j) * np.ceil(abs(j) / 2) if i else -np.ceil(abs(j) / 2) + 1))
#  ΔKi: |e| 大 → 削弱积分(防饱和/超调)；|e| 小 → 加强积分消除静差；偏差减小时再削弱
RULE_KI = _rule(lambda i, j: [2, 1, -1, -3][abs(i)] - (1 if i * j < 0 else 0))
#  ΔKd: |ec| 大而 |e| 小 → 加强微分抑制超调；|e| 大 → 减弱微分
RULE_KD = _rule(lambda i, j: round(abs(j) - abs(i)))


class FuzzyPI:
    """增量式模糊控制器: Δu = Ku · F(Ke·e, Kec·ec)，u = Σ Δu
       相当于非线性 PI：e 项起积分作用，ec 项起比例作用"""

    def __init__(self, Ke, Kec, Ku, dt=DT):
        self.Ke, self.Kec, self.Ku, self.dt = Ke, Kec, Ku, dt
        self.F = FuzzyTable(RULE_DU)
        self.reset()

    def reset(self):
        self.u = 0.0; self.e1 = None; self._u = 0.0

    def step(self, r, y):
        e = r - y
        ec = 0.0 if self.e1 is None else (e - self.e1) / self.dt
        self.e1 = e
        self._u = self.u + self.Ku * self.F(self.Ke * e, self.Kec * ec)
        return self._u

    def saturated(self, u_act):
        self.u = u_act      # 增量式天然抗饱和


class FuzzyPID(PID):
    """模糊自整定 PID: Kp = Kp0(1+αp·ΔKp/6)，Ki、Kd 同理；ΔK 由模糊推理得到(∈[-6,6])"""

    def __init__(self, Kp0, Ki0, Kd0, Ke, Kec, alpha=(0.6, 0.6, 0.6), dt=DT):
        super().__init__(Kp0, Ki0, Kd0, dt=dt)
        self.K0 = (Kp0, Ki0, Kd0)
        self.Ke, self.Kec, self.alpha = Ke, Kec, alpha
        self.Fp, self.Fi, self.Fd = FuzzyTable(RULE_KP), FuzzyTable(RULE_KI), FuzzyTable(RULE_KD)
        self.log = []

    def reset(self):
        super().reset(); self.e1 = None
        self.log = []

    def step(self, r, y):
        e = r - y
        ec = 0.0 if self.e1 is None else (e - self.e1) / self.dt
        self.e1 = e
        E, EC = self.Ke * e, self.Kec * ec
        ap, ai, ad = self.alpha
        self.Kp = self.K0[0] * (1 + ap * self.Fp(E, EC) / 6)
        self.Ki = self.K0[1] * (1 + ai * self.Fi(E, EC) / 6)
        self.Kd = self.K0[2] * (1 + ad * self.Fd(E, EC) / 6)
        self.log.append((float(self.Kp), float(self.Ki), float(self.Kd)))
        return super().step(r, y)


# ============================================================ 神经网络控制器
class SingleNeuronPID:
    """单神经元自适应 PID (改进的有监督 Hebb 学习规则)
         x1 = e(k)                       (积分通道)
         x2 = e(k)-e(k-1)                (比例通道)
         x3 = -[y(k)-2y(k-1)+y(k-2)]     (微分通道, 微分先行避免设定值突变冲击)
         Δu(k) = K·Σ w_i' x_i ,  w_i' = w_i / Σ|w_i|
         w_i(k+1) = w_i(k) + η_i·w_i(0)·ē(k)·ū(k)·[ē(k)+Δē(k)]
       · ē = e/100mm、ū = u/QE_MAX 为归一化量；
       · 用 e(k)+Δe(k)(≈ 对 e(k+1) 的预测) 代替 x_i 作为学习信号：偏差正在快速减小时
         学习方向反转，可抑制普通 Hebb 规则造成的积分权值持续增长和大超调；
       · 权值限制在 [0.3, 3]·w_i(0) 内，保证学习过程稳定。
       权值初值按经典 PID 增益设置，再由学习规则在线调整"""

    def __init__(self, Kp, Ki, Kd, eta=(0.5, 2.0, 1.0), dt=DT):
        w = np.array([Ki * dt, Kp, Kd / dt])
        self.K = w.sum(); self.w0 = w / self.K
        self.eta = np.array(eta); self.dt = dt
        self.reset()

    def reset(self):
        self.w = self.w0.copy(); self.u = 0.0; self.e1 = 0.0
        self.y1 = self.y2 = None; self._u = 0.0; self.log = []

    def step(self, r, y):
        e = r - y
        if self.y1 is None: self.y1 = self.y2 = y
        x = np.array([e, e - self.e1, -(y - 2 * self.y1 + self.y2)])
        wn = self.w / np.sum(np.abs(self.w))
        self._u = self.u + self.K * wn @ x
        z = (e / 100) * (self._u / QE_MAX) * ((2 * e - self.e1) / 100)
        self.w = np.clip(self.w + self.eta * self.w0 * z, 0.3 * self.w0, 3.0 * self.w0)
        self.e1, self.y2, self.y1 = e, self.y1, y
        # 等效 PID 增益 (Kp, Ki, Kd)
        self.log.append(np.array([self.K * wn[1], self.K * wn[0] / self.dt, self.K * wn[2] * self.dt]))
        return self._u

    def saturated(self, u_act):
        self.u = u_act


class BPNNPID:
    """BP 神经网络 PID (4-5-3)
       输入层: [r/100, y/100, e/100, 1]   隐层: tanh   输出层: (1+tanh)/2 ∈ (0,1)
       Kp = 2·Kp0·O1, Ki = 2·Ki0·O2, Kd = 2·Kd0·O3  (O=0.5 时即为经典 PID)
       增量式 PID: Δu = Kp·Δe + Ki·dt·e - Kd/dt·Δ²y (微分先行)
       性能指标 E = ½e²，梯度下降 + 动量项；∂y/∂u 用符号函数近似(取 G1>0 → +1)"""

    def __init__(self, Kp0, Ki0, Kd0, eta=0.02, alpha=0.05, nh=5, seed=1, dt=DT):
        self.Kmax = 2 * np.array([Kp0, Ki0 * dt, Kd0 / dt])
        self.eta, self.alpha, self.nh, self.seed, self.dt = eta, alpha, nh, seed, dt
        self.reset()

    def reset(self):
        rng = np.random.default_rng(self.seed)
        self.W1 = rng.uniform(-0.5, 0.5, (self.nh, 4))
        self.W2 = rng.uniform(-0.05, 0.05, (3, self.nh))   # 小权值 → 初始 O≈0.5
        self.dW1 = np.zeros_like(self.W1); self.dW2 = np.zeros_like(self.W2)
        self.u = 0.0; self.e1 = 0.0; self.y1 = self.y2 = None; self._u = 0.0
        self.prev = None; self.log = []

    def step(self, r, y):
        e = r - y
        # ---- 用当前误差 e(k) 对上一步网络输出进行反向传播
        if self.prev is not None:
            xin, h, o, xpid = self.prev
            # ∂E/∂O_l = -e·sgn(∂y/∂u)·∂Δu/∂O_l，e 与 Δu 分别按 100 mm、QE_MAX 归一化
            dE_dO = -(e / 100) * 1.0 * xpid * self.Kmax / QE_MAX   # sgn(∂y/∂u) = +1
            do = dE_dO * 0.5 * (1 - (2 * o - 1) ** 2)        # 输出层梯度
            dh = (self.W2.T @ do) * (1 - h ** 2)              # 隐层梯度
            self.dW2 = -self.eta * np.outer(do, h) + self.alpha * self.dW2
            self.dW1 = -self.eta * np.outer(dh, xin) + self.alpha * self.dW1
            self.W2 += self.dW2; self.W1 += self.dW1
        # ---- 前向计算
        xin = np.array([r / 100, y / 100, e / 100, 1.0])
        h = np.tanh(self.W1 @ xin)
        o = 0.5 * (1 + np.tanh(self.W2 @ h))
        K = self.Kmax * o
        if self.y1 is None: self.y1 = self.y2 = y
        xpid = np.array([e - self.e1, e, -(y - 2 * self.y1 + self.y2)])
        self._u = self.u + K @ xpid
        self.prev = (xin, h, o, xpid)
        self.e1, self.y2, self.y1 = e, self.y1, y
        self.log.append(K * np.array([1, 1 / self.dt, self.dt]))
        return self._u

    def saturated(self, u_act):
        self.u = u_act
