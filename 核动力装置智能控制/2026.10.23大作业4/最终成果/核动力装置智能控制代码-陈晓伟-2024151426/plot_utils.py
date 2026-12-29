"""plot_utils.py —— 统一的绘图风格(中文字体、颜色、保存)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import glob
# 注册中文字体 (Linux 下 Noto CJK; Windows/Mac 下自动回退到 SimHei / 微软雅黑 / 苹方)
for path in glob.glob("/usr/share/fonts/**/NotoSansCJK*.ttc", recursive=True):
    font_manager.fontManager.addfont(path)
_names = {x.name for x in font_manager.fontManager.ttflist}
for f in ["Noto Sans CJK SC", "Noto Sans CJK JP", "SimHei", "Microsoft YaHei", "PingFang SC", "WenQuanYi Micro Hei"]:
    if f in _names:
        plt.rcParams["font.sans-serif"] = [f, "DejaVu Sans"]
        break
plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 110, "savefig.dpi": 200,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})

POWER_COLORS = {"10%FP": "#d62728", "20%FP": "#ff7f0e", "30%FP": "#2ca02c",
                "50%FP": "#1f77b4", "100%FP": "#9467bd"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"figs/{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("saved figs/%s.png" % name)
