# 跨类别动态与静态 ALE 补充分析

输入来自 main 的 3e254a5b94da92a6373a9d7896c35c18992e2318，六份 dataset.json 的 SHA-256 见 audit.json。读取 SI、BP、FP 已转换至 MNI 的 dynamic 和 static 数据，不含 BP_mixed 和 FP_motion。脚本不会重新下载数据。

在仓库根目录的 NiMARE 0.22.1 环境中运行（重跑会更新本分析专属文件）。建议为 NiMARE 临时置换文件保留 15 GB 以上空间。

~~~powershell
python scripts/run_pooled.py check
python scripts/run_pooled.py all
python scripts/plot_pooled.py
~~~

可用 dynamic、static、overlap、contrast、matched 替代 all 单独重跑。overlap 依赖前两项。POOL_CORES 可调整并行核数。脚本沿用 scripts/run_cross.py 的 AAL3 定位。输入表存于 data/Pooled，输出存于 results/Pooled_10000。

## 样本与解释

- 单组 ALE 在同一刺激类型内按 Sample_ID 合并多类别坐标，并对同一样本的相同 MNI 三元组去重。Atkinson_2023_S01、Grosbras_2006_S01 在动态内合并，Willems_2010_S01 在静态内合并。动态 51 个样本、810 个坐标，静态 100 个样本、1,242 个坐标。沿用原输入的掩膜外坐标处理。依靠 ID 判重不能识别使用不同 ID 的同源样本。
- 共同体素为两个单组簇水平校正后显著图的描述性交集，26 邻接，报告质心。该交集包含两组中均使用的 Schultz_2009_S01，不代表独立重复验证，未另计算联合 p 值。
- contrast 对两组均移除 Schultz_2009_S01，保留动态 50、静态 99 个样本。使用双侧 ALESubtraction 在样本间置换，不使用合并组的阈值图限制差异检验。检验的是跨研究坐标汇聚差异，不能推断个体激活强度或类别无关的运动效应。
- matched 排除跨动静态及多类别样本，再在每个类别内按较小样本数等量无放回抽取，固定种子 20261203。各组 SI 17、BP 18、FP 10。仅为一次类别匹配的敏感性检查。该子集未匹配任务、样本量或坐标数，不能充当独立重复，也不能替代类别与动态属性的交互检验。
- 单组 ALE 使用 approximate 零分布，10,000 次蒙特卡洛校正。差异分析使用 10,000 次随机分组。均使用 ale_2mm 脑掩膜、成簇 p < .001、簇大小 FWE p < .05。新增总体比较作为探索性检验单独报告，不在原 9 组比较中，不宣称控制整个研究的错误率。匹配分析仅作敏感性检查。
- significant.csv 与两个方向的差异表按体积报告前的原始簇 ID 保存，mm3 为体积，abs_stat 为 ALE 或差异绝对值的峰值，方向以文件名为准。AAL3 为峰值最近体素标签。空表有表头。binary NIfTI 为原始 2 mm 网格的显著范围，cluster_logp_FWE 为簇大小校正的 −log10(p)。z.nii.gz 是单组未校正 Z 图，重跑时生成。图用 Nilearn MNI152 模板和最近邻掩膜采样。无显著差异时不生成相应差异切片。

## 计算环境

本次使用 NumPy 2.3.5。NiMARE 0.22.1 的 ALESubtraction 在全脑簇推断时需要约 8.5 GiB 的临时置换矩阵，另需内存计算分位数。pooled_memory.py 保留 NiMARE 的置换、双侧判定及簇统计定义，将绝对值分位数改为分块保留尾部顺序统计量，沿用本次 NumPy 的线性插值与浮点精度。按同符号六邻接体素构图，仅在超阈体素计算连通分量、最大簇体积及质量。python scripts/test_pooled_memory.py 可比对标准实现与节省内存版本的阈值和最大簇大小、质量。临时磁盘不足时请将 TMPDIR 或 Windows TEMP 设置到有足够空间的位置。
