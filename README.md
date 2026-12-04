# ALE_MetaAnalysis

## 生物运动 ALE 试跑

在 VS Code 终端激活已有的 `ale_meta` 环境（Python 3.11.18），从项目根目录运行：

```powershell
conda activate ale_meta
python run.py check --config config_bm.yaml
python run.py main --config config_bm.yaml --exploratory
```

最后一条命令分别拟合动态生物运动和静止身体知觉的 ALE。加上
`--group BM_dynamic` 或 `--group BM_static` 可单独运行某组。
`--exploratory` 允许当前样本量低于主分析门槛的静止组参加试跑。

配置采用 MNI 2 mm、体素成簇阈值 p = 0.001、5,000 次置换和簇大小层面
FWE p ≤ 0.05。NiMARE 在构建数据集时将 TAL 坐标转换到 MNI。
`allow_outside_mask: true` 让掩膜外峰触发提示后继续，保留输入坐标与原有推断掩膜。

脑图写入 `results/bm_5000_allow_outside/exploratory/<运行标识>/main/` 下的各组目录。
`significant_ALE.nii.gz` 是校正后的图，有显著簇时还会生成
`brain_slices.png` 和 `glass_brain.png`。连续 ALE 图为 `ale_stat.nii.gz`。

