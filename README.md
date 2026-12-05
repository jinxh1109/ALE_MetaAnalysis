# ALE 坐标元分析

从项目根目录运行命令。生物运动用 `config_bm.yaml`，社会互动用 `config_si.yaml`。每个主题的顺序是 **整理原文坐标 → 审核纳入和样本归并 → 导出分析表 → 质控 → 分组 ALE → 查看脑图与峰表**。

## 1. 文件放在哪里

| 路径 | 用途 |
|---|---|
| `data/BM激活坐标汇总.xlsx` | 生物运动原始文献、实验及峰坐标。更新文献和坐标时先改这里。 |
| `data/BM_import/review.csv` | BM 人工审核记录。保存纳入决定、坐标空间、样本编号及备注。 |
| `data/BM_import/prepare_coordinates.py` | 读取 BM 工作簿，生成审核表或按审核决定导出坐标。 |
| `data/BM_import/coordinates.csv` | 已审核的 BM 分析输入，由脚本导出。 |
| `data/SI/coordinates_template.csv` | 社会互动输入表模板。复制为同目录的 `coordinates.csv` 后填入真实数据。 |
| `data/example_synthetic.csv` | 测试代码用的合成数据。 |
| `config_bm.yaml`、`config_si.yaml` | BM 与 SI 各自的输入、分组、统计参数和输出目录。 |
| `config.yaml` | 跨主题通用配置，含 SI、BM 和 FP。默认输入 `data/coordinates.csv` 需自行提供，默认置换次数为 10,000。 |
| `run.py` | 命令行入口，提供质控、单组、组间对比、交集和敏感性分析。 |
| `ale_pipeline/` | `data.py` 负责校验、分组和合并同样本对比，`analysis.py` 负责 NiMARE 分析与绘图，`__init__.py` 定义 Python 包。 |
| `results/` | 运行后生成的质控表、统计图、峰表和图像。要保留用于汇报或论文的运行结果，请另行存档。 |
| `tests/test_data.py` | 数据加载、空表检查和样本归并测试。 |
| `requirements.txt`、`environment-lock.txt` | 依赖声明与版本快照。日常分析使用现有 Conda 环境。 |
| `.vscode/settings.json`、`.gitignore`、`.gitattributes` | VS Code 解释器配置、Git 忽略规则和文本换行规则。 |

## 2. 在 VS Code 中开始

打开 `ALE_MetaAnalysis` 文件夹。使用 **Python: Select Interpreter** 选择已有的 Conda 环境 `ale_meta`（Python 3.11.18）。下列命令使用 VS Code 的 PowerShell 终端。已激活环境时可直接从分析命令开始。

```powershell
conda activate ale_meta
python --version
```

## 3. 更新生物运动文献或坐标

### 3.1 更新工作簿

1. 在 `Publications（文献信息）` 增补文献及稳定的 `Study_ID`，填写 DOI、纳入状态、全脑分析状态和原文报告的坐标空间。
2. 在 `Experiments` 为每个对比分配唯一的 `Experiment_ID`，关联 `Study_ID`，核对对比名称和实际参与该对比的样本量。
3. 把峰录入 `Dynamic Coordinates` 或 `Static Coordinates`。保留原文坐标和正负号，每行记录一个峰，填写 `Coordinate_ID` 及对应实验。坐标写成数字。Talairach 坐标用 `TAL`，MNI 坐标用 `MNI`。NiMARE 在建数据集时会将 TAL 峰转换到 MNI。
4. 按预定标准核对对比，例如倒置、基线和动态与静态混合刺激。同一篇论文可含多个独立样本，多篇论文也可能复用同一批受试者。审核时按实际队列分配 `Sample_ID`。

### 3.2 生成新的审核表

先关闭正在编辑的 Excel 文件。在临时审核目录中生成本轮文件：

```powershell
$work = "data/BM_import/_update/$(Get-Date -Format 'yyyyMMdd-HHmmss')"
python data/BM_import/prepare_coordinates.py --input "data/BM激活坐标汇总.xlsx" --outdir "$work"
```

新目录的 `review.csv` 是按本轮工作簿生成的审核表。先看 `missing_coordinates.csv` 检查有没有文献或实验缺坐标，再用 `candidate_coordinates.csv` 的来源工作表和行号定位问题。第一次生成的 `coordinates.csv` 可能只有表头，这时还需要完成审核。

用 `Review_ID` 对照旧的 `data/BM_import/review.csv`。逐条确认未变的记录后再沿用旧决定，对新增、改过坐标或改过对比的记录重新审核。保留新表生成的来源字段、峰数和行号。在新表中填写：

| 字段 | 如何填 |
|---|---|
| `Decision` | `include` 纳入、`exclude` 排除、`pending` 待复核。只有 `include` 会导入分析。 |
| `Sample_ID` | 同一批参与者共用稳定编号。独立队列分别编号。 |
| `N` | 对比实际样本量，整数且至少为 2。同一 `Sample_ID` 的 N 必须一致，如有重叠子样本需先核实。 |
| `Space`、`Whole_brain` | 确认坐标空间 `MNI` 或 `TAL`。纳入的全脑分析填 `yes`。 |
| `Notes` | 记录排除、待核实、队列归并和坐标修正的理由。 |

保存为 **CSV UTF-8**，保留表头并检查 Excel 有没有改变编号、行号或坐标格式。审阅过程中如果又修改了源工作簿，请基于新工作簿重新生成审核表，再迁移仍适用的决定。

### 3.3 导出、质控并更新正式输入

```powershell
python data/BM_import/prepare_coordinates.py --input "data/BM激活坐标汇总.xlsx" --review "$work/review.csv" --outdir "$work"
python run.py check --config config_bm.yaml --input "$work/coordinates.csv"
```

每条命令成功后再继续。检查终端和 `results/bm_5000_allow_outside/quality_control/` 下的两张表。用 `group_counts.csv` 对照分组的文献数、实验数、独立样本数和峰数，用 `cohort_audit.csv` 核实哪些文献或对比共用了样本编号。确认新增记录进了正确分组，样本数变化符合预期。

确认无误后，一起替换现用审核表和分析输入，并检查差异：

```powershell
Copy-Item "$work/review.csv" "data/BM_import/review.csv"
Copy-Item "$work/coordinates.csv" "data/BM_import/coordinates.csv"
git status --short
git diff -- data/BM_import/review.csv data/BM_import/coordinates.csv
```

建议把本轮 Excel、审核表和导出 CSV 一起提交，方便日后复现。若只改审核决定、工作簿没变，可复制现用审核表到新的 `$work` 目录，在副本上审核，再从导出和质控这一步继续。

## 4. 跑生物运动 ALE

```powershell
python run.py check --config config_bm.yaml
python run.py main --config config_bm.yaml --exploratory
```

第二条命令分别拟合 `BM_dynamic`（动态生物运动）和 `BM_static`（静止身体知觉）。只跑一组时，在末尾加 `--group BM_dynamic` 或 `--group BM_static`。当前导出的表含动态 23 个、静止 13 个独立样本。普通模式至少需要 17 个独立样本，探索模式最低为 2。样本更新后以当次质控结果为准。

BM 和 SI 专用配置的单组分析都使用 MNI 2 mm、5,000 次置换、体素成簇阈值 p = 0.001、簇大小层面 FWE p ≤ 0.05。BM 配置允许掩膜外的峰提示后继续，并沿用原推断掩膜。若需要严格检查，把 BM 配置的 `allow_outside_mask` 设为 `false`，并核查终端指出的掩膜外峰。

## 5. 跑社会互动 ALE

仓库当前提供空白模板。社会互动的原始文献和审核记录整理好后再填分析表。BM 工作簿导入脚本依赖 BM 工作表结构，并固定输出 BM 标签。

```powershell
Copy-Item data/SI/coordinates_template.csv data/SI/coordinates.csv
```

每次新建表时复制一次。用 Excel 或编辑器填真实记录，一行一个峰，保存为 CSV UTF-8：

| 字段 | 填法 |
|---|---|
| `Study_ID`、`Experiment_ID`、`Sample_ID` | 分别记录文献、对比和独立受试者队列。一个对比的多个峰共用实验编号。 |
| `Domain`、`Stimulus` | 社会互动填 `SI`。按你的纳入方案将条件标为 `dynamic` 或 `static`，分别对应 `SI_dynamic` 和 `SI_static`。 |
| `N`、`Space`、`x`、`y`、`z` | 实际样本量、原文空间 `MNI` 或 `TAL`、原文毫米坐标。 |
| `Contrast`、`DOI` | 记录原文对比和文献 DOI，便于核查。 |
| `Whole_brain`、`Include` | 用 `yes` 或 `no`。进入 ALE 的记录应同时是 `yes`。 |

先执行质控，确认纳入记录和样本归并，再运行需要的组：

```powershell
python run.py check --config config_si.yaml
python run.py main --config config_si.yaml
# 只跑动态社会互动
python run.py main --config config_si.yaml --group SI_dynamic
# 样本量还未达到主分析门槛时，探索性试跑
python run.py main --config config_si.yaml --group SI_dynamic --exploratory
```

只有静态数据时把组名换成 `SI_static`。SI 配置使用严格掩膜检查。更新 SI 文献后，把复核通过的新峰追加到 SI 分析表，再执行质控与对应组的 ALE。

## 6. 其他分析与结果解读

| 阶段 | 何时运行 |
|---|---|
| `contrast` | 要直接检验动态与静止的差异时使用。将命令中的 `main` 换成 `contrast` 并去掉 `--group`。代码使用置换减法和 BH-FDR，若两组共享队列或样本数低于门槛会跳过。 |
| `conjunction` | 想查看两组显著范围的交集时使用。先用同一个配置、数据和探索/普通模式跑完两组 `main`，然后将命令中的 `main` 换成 `conjunction` 并去掉 `--group`。输出二值交集图。 |
| `sensitivity` | 逐一剔除独立样本后重跑 ALE，检查结果对单个样本的依赖。每次剔除都会重跑置换，建议用 `--group` 指定目标组。 |
| `paper-style` | 另一路固定 8 mm 核与 FDR 的流程。使用上面 BM/SI 的簇水平 FWE 方案时选 `main`。 |

`check` 只生成质控文件。`main` 也会先写质控表，再计算各组。脑图位于 `results/<主题输出>/exploratory/<运行标识>/main/<组名>/`，普通模式位于对应的 `primary/` 下。运行标识根据输入、配置和 NiMARE 版本生成。留存结果时一起保存对应的 `provenance.json`、分析输入 CSV 和配置。

- **`significant_ALE.nii.gz`** 是通过簇水平 FWE 的 ALE 值图。MRIcroGL 先打开 MNI152 解剖模板，再用 **Overlay → Add** 加载这张图。
- **`significant_mask.nii.gz`** 是显著簇的二值范围，可用于交集或叠加。**`clusters.csv`** 记录体积、峰值 ALE 和峰的 MNI 毫米坐标。
- **`brain_slices.png` 和 `glass_brain.png`** 仅在有显著簇时生成。默认切片位置由绘图库自动选取。想汇报某个峰时，在 MRIcroGL 按峰坐标定位切片。
- **`ale_stat.nii.gz`** 是连续 ALE 值图。若峰表只有表头，可用它查看整体分布，展示时注明未经显著性阈值筛选。
- **`ale_logp_desc-size_level-cluster_corr-FWE_method-montecarlo.nii.gz`** 保存用于筛选显著簇的簇大小校正结果，图值是 `−log10(p)`。

单组图回答该条件下哪里出现跨研究汇聚。两组的显著性差异请依据直接组间检验判断。

开发时可运行 `python -m pytest -q` 检查数据加载和样本归并。
