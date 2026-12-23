# CHARLS-Depression-Prediction

CHARLS 相邻波次抑郁症状筛查转阳预测。任务是用第 $t$ 波特征预测同一受访者第 $t+1$ 波 CES-D-10 是否达到 10 分。数据、逐条预测和运行产物只保留在本地。

## 最常用命令

在仓库根目录打开 PowerShell。首次使用先准备项目自己的 Python 3.12 环境和获授权的 `data/charls.csv`。

### 1. 只检查数据配对

不训练模型，也不创建运行目录。

```powershell
.\.venv\Scripts\python.exe -B pipeline.py --check-only
```

### 2. 默认复现论文和答辩稿

默认就是 `replay` 基线。它运行八个模型、三组逻辑回归基准、LASSO、Boruta、SHAP、八张 PNG 和离线看板。`--jobs 16` 是本机参考配置，跨机器不承诺逐位相同。

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
.\.venv\Scripts\python.exe -B pipeline.py
```

历史兼容别名 `--paper` 仍可使用，但不需要再写。

### 3. 不重训，独立重画已有批次

把 `<时间戳>` 替换成运行时显示的目录名。绘图脚本只读取三份收敛产物，不读取原始 CSV。

```powershell
.\.venv\Scripts\python.exe -B plots.py "runs/<时间戳>"
```

## 安装和数据

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path data | Out-Null
```

将获授权的整理版数据放到 `data/charls.csv`。`labels.csv` 只用于查阅变量定义。不要把数据、交接 ZIP 或运行目录加入 Git。

## 分析模式和常用选项

- 默认 replay 按原交接稿口径全队列三折调参，模型区间按记录重抽样 300 次，三组基准按受访者重抽样 1,000 次。
- `--nested` 启用修订版协议。每个外层训练折内按受访者分组三折调参和校准，区间按受访者整组重抽样，敏感度要求特异度至少 90%，SHAP 使用独立种子。
- `--min-age 45` 限制基线年龄下限。
- `--without-score` 移除基线 CES-D-10 总分，配对规则不变。
- `--models LR XGBoost` 只运行指定模型，适合快速测试。
- `--draws 20` 调整受访者重抽样次数。replay 的记录级抽样用 `--record-draws` 调整。
- `--no-plots --no-dashboard` 只保留数值产物。
- `--allow-unprotected` 仅用于临时目录或无 Git 目录的测试。启用后程序会打印醒目的隐私警告。

例如，运行以下命令。

```powershell
.\.venv\Scripts\python.exe -B pipeline.py --nested --min-age 45 --without-score --models LR XGBoost --draws 20
```

## 每批输出

`runs/<时间戳>/` 只保留以下内容：

```text
results.json       # settings、flow、模型、基准、指标、区间、折、LASSO、Boruta、SHAP
points.json        # 最佳模型的逐条 y、p 和模型名
plot_data.npz      # 折外预测和 SHAP 重画数组，使用 allow_pickle=False 读取
fig/               # roc、pr、cal_dca、lasso、boruta、shap_bar、shap_beeswarm、shap_force
dashboard.html     # 离线单文件看板，含阈值滑块
```

`results.json["settings"]["finished"]` 是完成标记。`plots.py` 只接受同时存在且相互一致的 `results.json`、`points.json` 和 `plot_data.npz`，缺字段会直接报错。

## 因果干预优先级分析（`causal_pipeline.py` / `causal_plots.py`）

在本地准备获授权的 `data/charls.csv` 和配套的 `data/labels.csv`。第一条命令检查连续三波队列，第二条估计风险差并比较有限名额下的分配策略。将第三条命令中的 `<时间戳>` 替换为第二条命令输出的批次时间戳，即可单独绘图。

```powershell
.\.venv\Scripts\python.exe -B causal_pipeline.py --check-only
.\.venv\Scripts\python.exe -B causal_pipeline.py --jobs 4 --draws 1000 --g-draws 300
.\.venv\Scripts\python.exe -B causal_plots.py "runs/causal_<时间戳>"
```

每个 `runs/causal_<时间戳>/` 目录包含以下本地产物。

```text
causal_results.json    # 队列、估计量、平衡诊断、敏感性分析、亚组与政策价值
causal_plot_data.npz   # 绘图用的数值汇总
fig/                   # 四张群体汇总图，由 causal_plots.py 生成
```

绘图只读取同一批次的 JSON 和 NPZ。分析不保存个人 ID、逐条预测或个体坐标。原始数据、运行目录和图片均只在本地使用，禁止加入 Git。

## 团队协作（不懂 Git 直接看这里）

- 完整的 Git 分支规则、AI 工作流程与隐私红线写在根目录 [AGENTS.md](AGENTS.md)。
- `main`（主干）与 `qiaoli/*`（负责人分支）**仅供查看，禁止直接修改或推送**；队友每次任务需基于最新 `main` 切出自己的 `<成员代号>/<简短任务>` 新分支（如 `zhangsan/report`），推送后通知负责人审查合并。
- **把任务交给你的 AI 时，直接在开头加上下面这句话即可**（无需手敲 Git 命令）：
  > 请先完整阅读本仓库根目录的 `AGENTS.md`，严格按其中的全分支进展检查、新建 `<成员代号>/<简短任务>` 分支和隐私红线规则，帮我完成以下任务：……

## 隐私和协作边界

仓库默认检查 `data/`、`runs/`、`incoming/` 和 `submission/` 均被 `.gitignore` 忽略且没有被跟踪。数据必须是本地普通文件，不能用符号链接、联接点或嵌套仓库替代。看板、`points.json`、`plot_data.npz` 和含个体解释的结果包含逐条信息，禁止直接共享。

常规代码和文档，包括 `AGENTS.md`、`pipeline.py`、`plots.py`、`README.md`、`requirements.txt`、`.gitignore`、`.gitattributes` 以及 `report/` 下的 `.tex`、`.bib` 和构建脚本，默认随团队 Git 协作。不得使用强制添加方式纳入被忽略的数据、运行目录、交付 PDF、局部样本图或 LaTeX 编译缓存。

## 报告撰写（LaTeX）

`report/main.tex` 是兼容课程 Word 模板的 IEEE Conference A4 双栏中文源文件，使用 XeLaTeX 与 BibTeX 编译。仓库根目录执行以下命令即可生成本地 `report/report.pdf`。脚本优先使用本地 `report/fig/` 中正文所需的完整图集，否则在 `runs/` 中按时间倒序查找匹配的已完成批次。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\report\build.ps1
```

清理 `report/.build/` 和本地 PDF 时可加 `-Clean`。用 `-FigDir` 指定与正文一致的配图目录，例如 `-FigDir "runs/causal_<时间戳>/fig"`。也可以把非个体汇总图放在本地 `report/fig/` 后重新编译。该目录及所有 PDF 均被忽略，不进入 Git。没有配图时，报告会显示带文件名的占位框。
