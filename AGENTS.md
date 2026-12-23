# 团队协作与 AI 工作规范（CHARLS-Depression-Prediction）

本仓库为课程团队协作仓库。所有协作者及协助开发的 AI 工具在执行任何修改、运行或 Git 操作前，**必须完整阅读并严格遵守本规范**。

---

## 一、分支角色与权限红线

| 分支 / 前缀 | 归属与用途 | 队友及队友 AI 的权限 |
|---|---|---|
| `main` | 主干定稿分支 | **只读**。严禁直接修改、提交（`commit`）、推送（`push`）或合并（`merge`）进 `main`；仅项目负责人（仓库管理员）审查合入 |
| `qiaoli/*` | 负责人专属开发分支 | **只读**。可拉取查看进展以避免重复劳动，严禁新建、提交、推送、改写或删除任何 `qiaoli/*` 分支 |
| `<成员代号>/<简短任务>` | 队友个人工作分支 | **仅限本人新建并操作**（例如 `zhangsan/age45-check`、`lisi/report-discussion`）；严禁修改或推送到其他队友的分支 |

- 只有当用户明确表明自己是项目负责人并给出明确指令时，才允许操作 `qiaoli/*` 或执行合并进 `main` 的操作；即便如此，仍须严守下文数据隐私红线。

---

## 二、AI 接到队友任务后的强制 5 步流程

### 第 1 步：先拉取并盘点全部分支进展（开工前必做）
在修改任何文件之前，必须先执行以下只读命令了解主干与全部活跃分支进展：

```bash
git fetch --all --prune
git branch -a
git log --all --oneline --decorate -n 25
```

对除 `origin/main` 之外的活跃远端分支（含 `origin/qiaoli/*` 与各位队友的分支），查看其改动范围：

```bash
git diff --stat origin/main...<remote-branch>
```

先用 **3–5 行中文** 向队友简要汇报：当前 `main` 状态、各活跃分支正在改动哪些文件、本次任务是否会与现有分支改到同一文件（尤其是 `report/main.tex`、`pipeline.py`、`plots.py`）。如存在同文件冲突风险，先提醒队友确认再动手。

### 第 2 步：切出新的个人工作分支（绝不在 `main` 或 `qiaoli/*` 上提交）
检查 `git status` 与 `git branch --show-current`：
- 若当前位于 `main`、`qiaoli/*` 或他人分支，立即基于最新 `origin/main` 切出新分支（分支前缀不得使用 `qiaoli/`）：
  ```bash
  git checkout -b <成员代号>/<简短任务> origin/main
  ```
- 若当前工作区已有本任务的未提交改动，先切新分支带走改动（`git checkout -b <成员代号>/<简短任务>`），确保 `main` 与 `qiaoli/*` 绝对不产生任何提交。
- 每次独立任务新建一个语义清晰的新分支，不把无关改动混在同一分支。

### 第 3 步：克制修改并完成本地验证
- **修改建模或绘图代码（`pipeline.py`、`plots.py`）**：
  - 不破坏默认 `replay` 口径与现有报告/答辩稿的复现基线；方法修订实验使用 `--nested` 或新增显式参数；
  - 至少运行 `pipeline.py --check-only`（有本地数据时）及与改动对应的最小验证，确保无语法或运行时报错。
- **修改论文源文件（`report/main.tex`、`report/references.bib`）**：
  - 本地执行 `powershell -NoProfile -ExecutionPolicy Bypass -File .\report\build.ps1` 验证编译通过；
  - 核查生成的 `report/report.pdf` **严格不超过 3 页**、无缺字、无未定义引用、无明显排版溢出。

### 第 4 步：提交前安全与范围检查
暂存前执行 `git status -uall`，提交前执行 `git diff --cached --stat`，逐项核实：
- 仅暂存本次任务相关的纯文本源码/文档（切勿无脑 `git add -A` 误收无关文件）；
- 提交清单中**绝对不含**任何被忽略的数据、运行目录、PDF、图片、虚拟环境或缓存；
- 改动文件中**绝对不含**本机绝对路径、密钥凭据、真实受试者记录或个体样本截图；
- 提交说明简洁准确，说明改动内容与验证情况。

### 第 5 步：只推送自己的新分支，并输出“合入申请摘要”
只推送到自己新建的分支：

```bash
git push -u origin <成员代号>/<简短任务>
```

完成后，在回复末尾给队友提供一段可直接复制发给负责人的简短摘要：
- **分支名**：`<成员代号>/<简短任务>`
- **改动文件与内容**：1–3 条要点
- **本地验证结果**：实际跑过的命令及通过情况
- **冲突提示**：是否与其他活跃分支改到同一文件

---

## 三、绝对禁止事项

1. **严禁**在 `main` 上执行 `commit`、`push` 或将其他分支 `merge` 进 `main`。
2. **严禁**新建、修改、提交、推送、变基或删除任何 `qiaoli/*` 分支或他人名下的分支。
3. **严禁**使用 `git push --force`、`git push --force-with-lease`、删除远端分支或改写已推送历史。
4. **严禁**使用 `git add -f` 强行提交被 `.gitignore` 忽略的文件。
5. **严禁**把以下敏感或本地文件纳入 Git、PR 描述、提交说明或对外转发：
   - 原始与派生数据：`data/`、`*.csv`、`*.npz`、`*.zip`、`incoming/`
   - 本地运行产物与看板：`runs/`（含 `points.json`、`plot_data.npz`、`dashboard.html`、个体力图）
   - 历史交付与打包件：`writing/八模型交接稿/`、`submission/`
   - 编译输出与缓存：`*.pdf`、`report/.build/`、`report/fig/`、`.venv/`、`.mpl/`、`.env`

---

## 四、仓库结构速查

- **Git 协作文件**：`AGENTS.md`、`README.md`、`pipeline.py`、`plots.py`、`requirements.txt`、`.gitignore`、`.gitattributes`、`report/main.tex`、`report/references.bib`、`report/build.ps1`（及后续新增的常规代码与文本文档）。
- **仅本地保留（Git 自动忽略）**：`data/`、`runs/`、`incoming/`、`submission/`、`writing/八模型交接稿/`、`report/.build/`、`report/fig/`、`report/report.pdf`、`.venv/`、`.mpl/`。
