# 心力衰竭数据分析与医疗大模型实践

本仓库包含三个任务，分别练习病例信息抽取、心力衰竭随访数据分析，以及面向医学背景新人的编程与科研绘图。

| 任务 | 内容 | 主要交付物 |
| --- | --- | --- |
| [Task 1](#task-1-病例信息抽取) | 将病例报告和心衰队列整理成结构化数据 | [抽取结果 JSON](task1/medical_extraction.json) |
| [Task 2](#task-2-随访死亡分析与-latex-论文) | 分析随访死亡的关联指标，比较三种预测模型 | [论文 PDF](task2/results/paper/paper.pdf) · [模型评估 CSV](task2/results/data%20analysis/model_metrics.csv) |
| [Task 3](#task-3-医疗大模型新人快速上手指南) | 配置 Python、调用 API、排查错误和复现科研图 | [指南 Markdown](task3/医疗大模型新人快速上手指南.md) · [指南 PDF](task3/医疗大模型新人快速上手指南.pdf) |

## 运行环境

以下命令均在仓库根目录的 Windows PowerShell 中运行。依赖版本见各任务的 `requirements.txt`，仓库指南记录的验证环境为 Python 3.14.10。首次运行时创建虚拟环境。

```powershell
python -m venv .venv
```

## Task 1 病例信息抽取

[抽取脚本](task1/extract_medical_info.py)读取[病例报告 PDF](task1/A%20case%20of%20portal%20vein%20recanalization%20and%20symptomatic%20heart%20failure.pdf)和[心力衰竭队列 CSV](task1/heart_failure_clinical_records_dataset.csv)。DeepSeek 处理 PDF 提取出的文本以及 CSV 的字段名和字段说明，CSV 的逐行数值由 Python 在本地整理。

[已有 JSON](task1/medical_extraction.json)包含 300 条记录，其中 1 条来自 PDF、299 条来自 CSV。每条记录包含来源、基本信息、症状、既往史、检查、诊断、治疗和随访结局，缺失的单值以 `null` 表示，空列表以 `[]` 表示。

先用 PDF 和 CSV 的前 3 条数据生成一份包含 4 条记录的样例。脚本会提示输入 DeepSeek API Key，输入内容不回显。

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\task1\requirements.txt
.\.venv\Scripts\python.exe .\task1\extract_medical_info.py --csv-limit 3 --output .\task1\reproduced\sample.json
```

处理完整 CSV 时可省略 `--csv-limit`，并用 `--output` 指定新的 JSON 路径。脚本的默认输出是 `task1/medical_extraction.json`。

## Task 2 随访死亡分析与 LaTeX 论文

[分析脚本](task2/results/data%20analysis/analyze_heart_failure.py)使用原始队列 CSV 做描述性统计、单因素关联检验和模型评估，并单独整理 PDF 病例。队列包含 299 条记录，其中 96 条在随访期间记录到死亡。脚本使用 11 项基线指标比较逻辑回归、随机森林和多层感知机（MLP），并输出一位虚构患者的示例预测。各患者的观察时长不同，结果供教学使用。

- 分析结果见[描述性统计](task2/results/data%20analysis/descriptive_statistics.csv)、[单因素检验](task2/results/data%20analysis/factor_tests.csv)、[队列汇总](task2/results/data%20analysis/cohort_summary.json)和[示例预测](task2/results/data%20analysis/patient_prediction.json)。
- 图表见[相关性热力图](task2/results/pictures/correlation_heatmap.png)、[ROC 曲线](task2/results/pictures/roc_curves.png)和[模型流程图](task2/results/pictures/model_workflow.pdf)。
- 论文见[编译后的 PDF](task2/results/paper/paper.pdf)和 [LaTeX 源文件](task2/results/paper/paper.tex)。

### 复现数据分析

分析在本地运行，无需 API Key。使用显式输入路径适配当前目录布局，生成的 CSV、JSON 和 PNG 集中放在 `task2/reproduced/paper/results/`，供后续论文编译读取。

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\task2\results\requirements\requirements.txt
$paperBuild = '.\task2\reproduced\paper'
.\.venv\Scripts\python.exe '.\task2\results\data analysis\analyze_heart_failure.py' `
  --pdf '.\task2\results\reference\A case of portal vein recanalization and symptomatic heart failure.pdf' `
  --csv '.\task1\heart_failure_clinical_records_dataset.csv' `
  --output (Join-Path $paperBuild 'results')
```

### 重新生成论文 PDF

完成上一节的分析后，继续在仓库根目录执行。编译需要安装 XeLaTeX、CTeX 宏包和 Fandol 字体，并确保当前终端能执行 `xelatex --version`。运行两遍 XeLaTeX 以更新图表和文献的交叉引用。

```powershell
$paperBuild = '.\task2\reproduced\paper'
$paperSources = @(
  '.\task2\results\paper\paper.tex'
  '.\task2\results\paper\generate_paper_data.py'
  '.\task2\results\data analysis\workflow.tex'
)
Copy-Item -LiteralPath $paperSources -Destination $paperBuild
.\.venv\Scripts\python.exe (Join-Path $paperBuild 'generate_paper_data.py')
Push-Location -LiteralPath $paperBuild
xelatex -halt-on-error paper.tex
xelatex -halt-on-error paper.tex
Pop-Location
```

生成的论文位于 `task2/reproduced/paper/paper.pdf`。

## Task 3 医疗大模型新人快速上手指南

指南面向首次接触编程的医学背景同学，使用前两个任务的资料带读者完成三组练习。

1. 在 VS Code 中配置 Python，调用 DeepSeek API 复现 Task 1 的小样本抽取。
2. 用实际命令、完整报错和最小示例定位问题，以 Task 2 的路径排查为例。
3. 用原始数据和绘图代码复现科研图，核对生成图中的数值、单位和标注。

可在线阅读 [Markdown 版](task3/医疗大模型新人快速上手指南.md)，或下载 [PDF 版](task3/医疗大模型新人快速上手指南.pdf)。

## AI 协作记录

[AI 对话记录](AI_chat_records.md)收录了三个任务的协作链接，分别对应数据清洗、LaTeX 论文撰写和新人指南撰写。
