# 跨类别动态与静态刺激的 ALE 结果

- Pooled_slices 和 Pooled_surface 各有 PNG、PDF 两版。A、B 用同一色标显示通过簇水平 FWE 校正的区域内的未校正体素 Z 值。C 为显著掩膜的描述性叠加。蓝绿色仅动态，橙色仅静态，紫色为同一体素同时显著。单一颜色不能证明组间差异。
- 切片为 MNI 冠状面，图左为左半球。MTG 颞中回，FG 梭状回，HPC 海马，AMY 杏仁核，PCu 楔前叶，SMA 辅助运动区，IFGtri 和 IFGop 分别为额下回三角部和盖部。
- 表面图使用 fsaverage5。若同一顶点在不同深度分别命中两组而无重叠体素，显示最靠近皮层中层的命中类别。projection_QC.csv 记录各簇是否有体素被采样和显示，不代表深部结构的完整范围。
- Pooled_table.docx 可编辑，PDF 为单页打印版。A、B 各列每簇主峰，Mean Z 由已保存的 Z 图估算。C 列出 8 个空间交集的几何中心（共 3522 个体素，28176 mm³）。D 汇总双向差异检验。总体和类别匹配检验均未发现显著差异簇，因此未绘制差异激活图。

在仓库根目录使用项目 Python 环境运行以下命令，表格另需 python-docx。最后一行使用 LibreOffice 转为 PDF。

```sh
python scripts/check_pooled.py
python scripts/pooled_figures.py
soffice --headless --convert-to pdf --outdir results/Pooled_10000/figures results/Pooled_10000/figures/Pooled_table.docx
```
