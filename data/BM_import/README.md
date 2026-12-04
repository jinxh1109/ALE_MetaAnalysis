使用新版 BM激活坐标汇总(3).xlsx。已修复 CSV 编码及 Excel 自动日期问题，新的脚本生成 rows 2-7 形式避免自动日期。
将 prepare_coordinates.py 放在项目根目录，将 review_checked.csv 放 data/bm_import/，使用以下命令：
python prepare_coordinates.py --input "data/BM激活坐标汇总(3).xlsx" --outdir data/bm_import --review data/bm_import/review_checked.csv
python run.py check --input data/bm_import/coordinates.csv

本包 output 已实际生成并通过 run.py check。38 个用户纳入块保留，4 个不一致块暂 pending。Iseki 两对比与 Jung：原始新版为 MNI、审核为 TAL，确认后修改 Space 和 Decision。Willems：原始新版 37 坐标、审核旧版 22，确认全部坐标及 N=32 是否来自同一分析群体；若分左右手独立群组需修改原始实验和坐标链接再提取。未改变任何原始坐标数字、用户其他纳入判断。注意 baseline、倒置、旋转身体等仍需要按预注册标准决定是否纳入。输出是当前部分审核数据；不要称为正式完整分析。
