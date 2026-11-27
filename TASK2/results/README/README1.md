# LaTeX 论文

[论文 PDF](../task2/paper.pdf)、[LaTeX 主文件](../task2/paper.tex) 与 [自动生成的数据文件](../task2/results_generated.tex) 位于 `task2`。正文借鉴了用户提供的 Li 等论文模板的结构式摘要、双栏正文和图表说明。作者信息未提供，可在 `paper.tex` 的 `\PaperAuthor` 中填写。

## 从分析输出重新生成论文

在仓库根目录运行以下命令。先按 [Task 2 说明](../task2/README.md) 安装分析依赖。编译可使用 Tectonic，或安装了 CTeX 与 Fandol 字体的 XeLaTeX。

```powershell
.\task2\.venv\Scripts\python.exe .\task2\analyze_heart_failure.py
python .\task2\generate_paper_data.py
Push-Location task2
tectonic paper.tex
Pop-Location
```

使用 XeLaTeX 时，在 `task2` 中运行两遍 `xelatex -halt-on-error paper.tex`，以解析图表交叉引用和参考文献。

分析脚本默认输出虚构患者预测。生成脚本据此读取 `task2/results/` 中的 CSV 和 JSON，更新 `results_generated.tex`。论文直接引用分析生成的 PNG。心衰预测流程图通过 [workflow.tex](../task2/workflow.tex) 绘制，并读取同一组 LaTeX 变量。在 `task2` 中编译 `model_workflow.tex` 可单独导出流程图 PDF。使用现有输出时，可以从生成脚本或编译步骤开始。

| 论文内容 | 对应分析输出 |
| --- | --- |
| 摘要人数、样本划分、模型参数 | [cohort_summary.json](../task2/results/cohort_summary.json) |
| 表 1 的分位数和异常候选数、实际观察时长 | [descriptive_statistics.csv](../task2/results/descriptive_statistics.csv) |
| PDF 病例信息及页码 | [pdf_case.json](../task2/results/pdf_case.json) |
| 表 2 的关联指标排序、组均值和校正 p 值 | [factor_tests.csv](../task2/results/factor_tests.csv) |
| 表 3 的交叉验证和测试表现 | [model_metrics.csv](../task2/results/model_metrics.csv) |
| 图 1 的训练流程、样本数、验证参数与演示模型 | [分析脚本](../task2/analyze_heart_failure.py)、[队列汇总](../task2/results/cohort_summary.json)、[示例预测](../task2/results/patient_prediction.json) |
| 图 2、图 3 | [相关性热力图](../task2/results/correlation_heatmap.png)、[ROC 曲线](../task2/results/roc_curves.png) |
| 虚构患者的完整输入和概率 | [patient_prediction.json](../task2/results/patient_prediction.json) |
