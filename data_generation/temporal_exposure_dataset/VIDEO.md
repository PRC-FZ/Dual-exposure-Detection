# 视频生成和逐帧验证
在同一目录安装 Python numpy scipy pillow 及 PATH 上的 ffmpeg 和 ffprobe。使用新目录运行

    python generate.py --config video.json --out demo
    python verify_dataset.py demo/train/seq_000031

验证工具需要 save_raw=true。默认三种长曝光会生成带框预览。默认灰度；mode 改 rgb 开启彩色。
mixtures 中每行是 [概率,下界,上界]，按行概率抽档，档内连续均匀，各组独立，总概率须为1。star_flux、debris_flux 为每个短帧基准电子数，实际碎片通量随光变。depth=0 时不闪烁且 glint 不生效。speed 是相对速度 px/s，accel_px_s2 是表观加速度大小，方向随机。所有默认值是演示先验。曝光时间为 1/fps，改变 fps 时请相应调整每帧光子预算。
scene 每段抽一次。texture_rms_e 为低频纹理，fixed_pattern_rms_e 为固定偏差，row_rms_e 为逐帧行偏差，read_rms_e 为读出噪声。hot_ppm 和 transient_ppm 为每百万像素中固定热像素及逐帧瞬时干扰的期望数，设为 [0,0] 可关闭。jitter_px 与 jitter_hz 为全场共用的平滑指向扰动。display_e 仅控制显示，训练定量分析建议使用 raw.npy。
每路视频 tracks.jsonl 每行一帧，source_frame 是原短帧末帧号，start/end 均包含。labels 为 YOLO，0 星 1 碎片。scene.json 保存全部 ID 的 frame_xy、bounds 与 frame_flux。长框覆盖全部采样位置，暗段也算入。弱目标按近似 SNR 过滤，干扰无标签。验证脚本核对帧数、PNG 与线性均值、标签与 tracks 对应关系。

