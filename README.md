# 社会信息加工 ALE 元分析

当前包含社会互动（SI）和生物运动与身体知觉（BP）。在 VS Code 打开项目根目录，使用 PowerShell。已有正式结果时可以直接从定位和制图开始。

## 环境与检查

```powershell
cd E:\ALE_MetaAnalysis
conda activate ale_nimare_0221
python -c "import nimare; print(nimare.__version__)"
python scripts/run_si.py check
python scripts/run_bp.py check
```

正式分析使用 Python 3.11 和 NiMARE 0.22.1。已有环境运行正常时无需重装。新环境可执行 `python -m pip install -r requirements.txt`。仓库原有的 environment-lock.txt 记录的是 NiMARE 0.5.5，不能用于恢复正式环境。要记录本机当前版本，在确认环境后运行 `python -m pip freeze | Set-Content -Encoding ascii environment-lock.txt`，提交前检查是否含本地路径或私有地址。

| 领域 | 输入 | 动态 样本/坐标 | 静态 样本/坐标 | 合并 样本/坐标 |
|---|---|---:|---:|---:|
| SI | data/SI/coordinates_all.csv 和 config_si.yaml | 19/261 | 17/276 | 36/537 |
| BP | data/BP/BP激活坐标汇总.xlsx，参数见 scripts/run_bp.py | 22/286 | 19/182 | 43/497 |

计数对应当前数据版本。BP 按样本合并对比、转换 Talairach 坐标并去重。BP_mixed 的两个样本共 29 个坐标只进入 BP_all。BP_all 工作表用于一致性校验。默认排除 Calvo-Merino_2005。检查输出中的 outside_mask.csv 保留掩膜外坐标供核查。

## 定位与制图

使用 AAL3/AAL3v1.nii 和 AAL3/AAL3v1.xml。以下命令会更新所选结果目录中的同名派生文件。

```powershell
python scripts/si_locate.py
python scripts/si_surface_3color.py
python scripts/si_table.py
python scripts/si_diagnostics.py
python scripts/si_diagnostics_report.py
python scripts/bp_locate.py
```

- SI 脚本共用 scripts/si_paths.py。默认识别 results/SI_10000/formal 或其唯一含 SI_all/clusters.csv 的运行子目录。如果有多个版本，使用 `$env:SI_RUN = "."` 选择 formal 本身，或将点替换为运行子目录名。完成后用 `Remove-Item Env:SI_RUN` 清除选择。
- SI_AAL3 保存 Excel、切片图和新生成的 Word 三线表。三线表模板针对本次 22 簇、3 个重叠区及双向差异均为零的结果，数据变化后须复核。历史归档中的 Word 表可能在 SI_Table1_10000 下。
- SI_surface_3color 输出三色脑表面图和投影质控表。紫色源于三维体素交集。SI_diagnostics 输出逐样本贡献和剔除样本后的 ALE 相对变化，不检验剔除后是否仍显著。
- BP 定位脚本优先读取 results/BP_10000/formal 中直接保存的结果，否则查找唯一已完成的运行子目录。输出在 BP_AAL3。多个版本并存时请核对脚本中的 src。

## 重新分析时使用

```powershell
python scripts/run_si.py test
python scripts/run_bp.py test
python scripts/run_si.py all
python scripts/run_bp.py all
```

test 使用 32 次置换并写入 TEST_ONLY。all 使用 10,000 次置换，2 mm 各向同性 MNI 网格，成簇 p < .001，簇大小 FWE p < .05。main 运行三个单组，overlap 计算动态和静态显著图的描述性交集，contrast 执行双向差异检验。交集不单独提供联合推断的 p 值。

正式输出按领域写到 results 下的 SI_10000 或 BP_10000，再进入 formal/运行编号。编号取决于输入、配置和脚本内容。check 也会创建质控目录。程序会跳过同一编号下带 DONE 的已完成分析。不要将不同编号的结果混合。仅修复路径无需重新置换。
