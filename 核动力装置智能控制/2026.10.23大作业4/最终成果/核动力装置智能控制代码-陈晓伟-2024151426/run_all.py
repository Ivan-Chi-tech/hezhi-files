"""run_all.py —— 按顺序运行全部题目 (结果图在 figs/，数据表在 results/)
   用法: python run_all.py            (使用已整定好的 design_params.json)
         python run_all.py --retune   (重新进行智能控制器参数网格搜索，约 5 分钟)"""
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("figs", exist_ok=True); os.makedirs("results", exist_ok=True)
import q1_model, q2_analysis, q3_pid
q1_model.main(); q2_analysis.main(); q3_pid.main()
if "--retune" in sys.argv or not os.path.exists("design_params.json"):
    import tune_intelligent; tune_intelligent.main()
import q6_pso; q6_pso.main()          # PSO 结果供 designs.build("PSOPID") 使用
import q4_fuzzy, q5_nn, q7_compare
q4_fuzzy.main(); q5_nn.main(); q7_compare.main()
