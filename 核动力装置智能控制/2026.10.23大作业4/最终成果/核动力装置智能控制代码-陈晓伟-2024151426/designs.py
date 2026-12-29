"""designs.py —— 按名称和功率点构造已整定好的控制器 (参数来自 q3 / design_params.json / q6 结果)"""
import json, os
from sg_model import DT
from controllers import PID, FuzzyPI, FuzzyPID, SingleNeuronPID, BPNNPID
from q3_pid import PID_GAINS

_DP = json.load(open(os.path.join(os.path.dirname(__file__), "design_params.json"), encoding="utf-8"))
_PSO_FILE = os.path.join(os.path.dirname(__file__), "results", "pso_gains.json")

NAMES = {"PID": "经典PID", "FuzzyPI": "模糊控制", "FuzzyPID": "模糊自整定PID",
         "SNPID": "单神经元PID", "BPPID": "BP神经网络PID", "PSOPID": "PSO优化PID"}


def build(name, P):
    Kp, Ki, Kd = PID_GAINS[P]
    d = _DP[P].get(name, {})
    if name == "PID":
        return PID(Kp, Ki, Kd)
    if name == "FuzzyPI":
        Kec = 6 / d["ECmax"]
        return FuzzyPI(Ke=6 / d["Emax"], Kec=Kec, Ku=d["g"] * Kp * DT / Kec)
    if name == "FuzzyPID":
        a = d["alpha"]
        return FuzzyPID(Kp, Ki, Kd, Ke=6 / d["Emax"], Kec=6 / d["ECmax"], alpha=(a, a, a))
    if name == "SNPID":
        return SingleNeuronPID(Kp, Ki, Kd, eta=tuple(d["eta"]))
    if name == "BPPID":
        return BPNNPID(Kp, Ki, Kd, eta=d["eta"])
    if name == "PSOPID":
        g = json.load(open(_PSO_FILE, encoding="utf-8"))[P]
        return PID(*g)
    raise ValueError(name)
