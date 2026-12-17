# Sliding exposure dataset

短长曝光仿真与训练工具。默认生成模拟数据，无需论文工程或真实影像。概率分布是演示先验，未用相机实测数据标定。Python 3.13、PyTorch 2.10 环境通过 CPU 冒烟测试。

## 快速运行

在解压目录中执行，输出目录必须未被使用。生成和 YOLO 导出只依赖 NumPy、SciPy、Pillow。读取器和自测还需要 PyTorch。可选视频预览需要 PATH 上有 FFmpeg。

    python -m pip install -r requirements.txt
    python test_pipeline.py
    python generate.py --config generate.json --out data
    python export_yolo.py data yolo36 --window 36 --stride 2

默认 2 条训练、1 条验证，每条 50 帧。先用小样本核对可见性和存储量。每条序列共用一个背景、相机参数和目标集合。分割在序列级完成，合并不同批次时保持 seed 范围不重叠。已有视频数据只要有 raw.npy 和 tracks.jsonl 就能直接读取。只有 train 时需另生成独立验证集。

## PyTorch

    from loader import ExposureDataset, collate
    from torch.utils.data import DataLoader
    ds = ExposureDataset("data", split="train", window=36, stride=2)
    batch = next(iter(DataLoader(ds, batch_size=2, collate_fn=collate)))
    print(batch["image"].shape, batch["short_boxes"][0], batch["long_ids"][0])

默认 image 为 B × 3 × H × W，通道依次是当前短曝光、最近 K 帧均值、绝对差，数值按 4095 归一，RGB 先取通道均值。clip=True 返回 B × K × C × H × W 的完整窗口。每个样本保留 short_boxes、long_boxes，格式是类别和归一化 cx cy w h，类别 0 恒星、1 碎片。short_ids 和 long_ids 与各自框逐行对应。同一视场两路可见目标数可能不同，关联时用 seq 和 ID。变长标签以列表传递，空帧框形状为 (0,5)。几何增强须在整个窗口同步应用。若模型内部已计算差分，输入仅取 batch["image"][:, :2]。检测头、损失和训练循环由使用者提供。

每个 K 返回 floor((F-K)/stride)+1 个样本，最早末帧 K-1。原始数据为 T,H,W,C 的 uint16 线性 DN。训练按样本内存映射读取，不解码 MP4。tracks.jsonl 额外保留被阈值过滤的对象及 SNR 估计。全轨迹框包含暗段。当前不支持目标中途入场或离开，长视频过快时会提示超出视场。

## 多帧编码

    import numpy as np
    from temporal import encode, mec
    raw = np.load("data/train/seq_000031/raw.npy", mmap_mode="r")
    z = encode(raw[:36], code=[1]*6+[0]*18+[1]*12, parts=4)
    print(z.keys(), z["windows"].shape)

输入按时间从早到晚。short 是最新帧，long 是窗口均值，difference 是绝对差，ratio 是 (L+1)/(S+1)。windows 分成最多 parts 个连续子窗口求均值。coded 用非负快门权重归一加权。events 是对数阈值极性净计数，各窗口起点重置。单独调用时默认使用传入帧，可传 event_source 指定干净序列。生成器 save_encodings=true 时使用无噪声模拟信号作为事件源，和含噪短帧估计的结果不同。该近似不等同事件相机实测。学习式预测和九目演示不在训练核心中。

## 数据配置

generate.json 的 windows 为滑动长度，fps 决定满占空短曝光时间，改变帧率时需同步调整光子预算。mixtures 每行是 [概率, 下界, 上界]，组内概率和为 1。参数单位为电子数、像素、秒。save_raw 保持 true 以支持读取器。save_images 开启逐帧 PNG 和 YOLO 文本，save_video 另需开启 save_images，save_encodings 开启各长窗额外 NPZ。默认三项关闭。500 帧单通道 512 × 512 原始数据约 250 MiB，不含标注。

YOLO 导出只保留有完整长窗的成对帧。images/labels 对应短曝光，long_images/long_labels 对应长曝光，匹配键是序列名和末帧号。PNG 采用显示映射。data.yaml 与 long_data.yaml 分别用于单路训练，移动文件后需更新根路径。双路联合训练应使用配对读取器。测试只检查数据和梯度，不代表检测精度。


## 视频演示

完整视频生成和验证见 [VIDEO.md](VIDEO.md)。训练配置为 generate.json，视频配置为 video.json。
