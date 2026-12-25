# 社会视觉信息加工 ALE 元分析

在 VS Code 打开项目根目录，使用 PowerShell。正式分析采用 Python 3.11 和 NiMARE 0.22.1。新环境可运行 `python -m pip install -r requirements.txt`。已有正式结果可直接制图。

## 数据与配置

| 领域 | 配置 | 输入及规则 |
|---|---|---|
| SI 社会互动 | config_si.yaml | data/SI/coordinates_all.csv，MNI 坐标。Munin_2025_S01 仅纳入动态条件 |
| BP 生物运动与身体知觉 | config_bp.yaml | data/BP/BP激活坐标汇总.xlsx，mixed 仅纳入 BP_all，默认排除 Calvo-Merino_2005 |
| FP 面孔知觉 | config_fp.yaml | data/FP/Face_FP.xlsx，motion 单独分析。低于 17 个样本仅提示探索性解读 |

原始工作簿保留在各领域目录。SI 的历史动态分表保存在 data/SI/archive，保留原始对比文字及数值精度，不参与计算。检查命令会更新 data/领域/prepared 下的派生表。主表记录整理后的 MNI 坐标，分组输入文件对应各次分析。实际运行参数、输入摘要及样本见 results/领域_10000/audit.json。

```powershell
cd E:\ALE_MetaAnalysis
conda activate ale_nimare_0221
python scripts/run_si.py check
python scripts/run_bp.py check
python scripts/run_fp.py check
```

仅需重新分析时，将 check 换为 test（32 次置换）或 all（正式分析）。默认网格为 2 mm 各向同性，10,000 次置换，成簇 p < .001，簇水平 FWE p < .05。改变配置前请保留既有结果和 audit.json。

## 跨领域图表

已有 results/Cross_10000/cluster_overlap 时可直接运行以下命令，输出保存在 results/Cross_10000 及其 surfaces 目录。需要 AAL3/AAL3v1.nii 和 AAL3/AAL3v1.xml。

```powershell
python scripts/si_bp_surface.py
python scripts/shared_tables.py
python scripts/cross_surfaces.py
```

- SI_BP_3color 的紫色包含 SI 与 BP 的完整交集。Cross_4color 隐藏恰好两个领域的重叠，Cross_7color 展示所有类别。
- Shared_AAL3.docx 和 CSV 汇总 SI ∩ BP 与 SI ∩ BP ∩ FP。坐标为三维重叠区几何质心，非 ALE 峰值。only 只描述阈值图的覆盖范围，不能替代差异检验。
- 如需重建交集，先运行 `python scripts/run_cross.py overlap`。cluster_overlap 取显著簇的描述性交集。voxel_FWE_joint 取每张体素 FWE 图 p < .05/9 后的交集。按相同样本 ID 排除的操作用于差异分析，交集使用各领域原图。
- 跨领域置换差异分析使用 run_cross.py 的 all、dynamic、static 三个独立命令。这里 all 仅代表合并刺激条件。已有结果见 contrast_same_ID，9 组比较采用 .05/9 阈值。

## 其他脚本

各领域的 locate、table、surface、figures、slices 脚本用于定位或制图。diagnostics 脚本计算贡献和逐样本剔除影响。更新输入后需复核依赖固定样本数和簇数的图表。MACM 种子区尚未选定。
