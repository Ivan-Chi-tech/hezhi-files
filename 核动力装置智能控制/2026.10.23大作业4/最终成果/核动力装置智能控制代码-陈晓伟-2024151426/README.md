# CPR1000 蒸汽发生器水位智能控制大作业 —— 程序说明

环境: Python 3.9+，pip install numpy scipy matplotlib
运行: python run_all.py           # 依次完成第1~7题，图在 figs/，指标表在 results/
      python run_all.py --retune  # 重新网格搜索智能控制器参数(约5分钟)

| 文件 | 内容 |
|---|---|
| sg_model.py | 模型参数、传递函数/状态空间、ZOH离散化、闭环仿真、性能指标 |
| controllers.py | PID、模糊控制、模糊自整定PID、单神经元PID、BP神经网络PID |
| q1_model.py ~ q7_compare.py | 第1~7题 |
| tune_intelligent.py | 智能控制器设计参数整定 |
| designs.py / plot_utils.py | 控制器构造 / 绘图工具 |
| figs | 代码运行完后的图片保存文件夹 |
| results | 代码运行过程中的具体数据 |