# Ultralytics 代码修改清单

本文档记录了从原始 Ultralytics 8.4.40 出发所做的全部修改，按修改目的分为四类。

---

## 一、新增文件

### 1. `ultralytics/nn/modules/dual_stream.py`
**新建文件**，包含全部自定义网络模块（~220 行）：
- `SplitStream` — 将输入按通道拆分为 N 流，每流用独立 1×1 Conv
- `DualConv` — N 流独立卷积，每流有自己的 Conv2d+BN+SiLU 权重
- `CrossAttention` — 自注意力 + 交叉注意力门控，固定 0.5/0.5 加权
- `CrossAttentionLGA` — CrossAttention 的可学习门控版本（`gate_alpha=True`）
- `DualFusion` — 1×1 Conv 融合 N 流 + SE 通道注意力
- `MultiBranch` — 四分支多尺度（标准Conv + MaxPool-Conv-Up + 空洞Conv d=2 + 空洞Conv d=4）+ 残差连接

---

## 二、模块注册（让 YAML 能用自定义模块）

### 2. `ultralytics/nn/modules/__init__.py`
**修改位置**：第 96-102 行（import）、第 156-163 行（__all__）

**修改内容**：
```python
# import 部分新增：
from .dual_stream import (
    CrossAttention, CrossAttentionLGA, DualConv, DualFusion,
    MultiBranch, SplitStream,
)

# __all__ 部分新增：
"CrossAttention", "CrossAttentionLGA", "DualConv", "DualFusion", "MultiBranch",
```

**作用**：使 YAML 配置中的 `DualConv`、`CrossAttention`、`CrossAttentionLGA`、`DualFusion`、`MultiBranch`、`SplitStream` 能被 ultralytics 的模型构建器识别。

### 3. `ultralytics/nn/tasks.py`
**修改位置**：第 47-53 行（import）、第 1587-1600 行（module registry dict）

**修改内容**：
```python
# import 新增：
CrossAttentionLGA,

# parse_model 函数的模块注册字典新增：
CrossAttention,
CrossAttentionLGA,
DualConv,
DualFusion,
MultiBranch,
```

**作用**：在 `parse_model()` 中将模块名映射到实际类。

---

## 三、多模态数据加载（核心修改）

### 4. `ultralytics/data/utils.py`
**修改位置与内容**：

**(a) `img2label_paths()` — 第 60-73 行**
```python
# 原代码只支持 /images/ → /labels/ 转换
# 新增支持 /long_images/ → /long_labels/ 转换
pairs = [
    (f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"),
    (f"{os.sep}long_images{os.sep}", f"{os.sep}long_labels{os.sep}"),  # 新增
]
```
**作用**：使标准 YOLO 加载器能从 `long_images/` 目录正确找到 `long_labels/` 标签。

**(b) `_validate_modality_channels()` — 第 414-433 行（新增函数）**
```python
def _validate_modality_channels(modality_channels, split_paths=None):
    if not isinstance(modality_channels, list) or len(modality_channels) < 2:
        raise SyntaxError(...)
    for i, ch in enumerate(modality_channels):
        if not isinstance(ch, int) or ch <= 0:
            raise SyntaxError(...)
    if split_paths and len(modality_channels) != len(split_paths):
        raise SyntaxError(...)
```
**作用**：验证数据集 YAML 中 `modality_channels` 字段的格式（至少 2 个模态，每模态通道数为正整数，与路径数一致）。

**(c) `check_det_dataset()` — 第 490-511 行**
```python
# 新增多模态支持：
modality_channels = data.get("modality_channels")
if modality_channels is not None:
    _validate_modality_channels(modality_channels, ...)
    data["channels"] = sum(modality_channels)  # 总通道数 = 各模态通道数之和
    data["modality_channels"] = modality_channels
else:
    data["channels"] = data.get("channels", 3)  # 默认 3 通道
```
**作用**：（1）检测数据集 YAML 中是否定义了 `modality_channels`；（2）自动计算总通道数；（3）将通道信息存入 data dict 供后续使用。

**(d) `get_flops()` — 第 443-444 行**
```python
# 原代码：im = torch.empty((1, p.shape[1], ...))
# 改为：
ch = getattr(model, 'yaml', {}).get('channels', p.shape[1])
im = torch.empty((1, ch, ...))
```
**作用**：修复自定义模型（DualConv 首参数 in_channels=1 但实际输入 2ch）的 GFLOPs 计算错误。

### 5. `ultralytics/data/base.py`
**修改位置**：第 119-127 行、第 465 行

**(a) 多模态数据集初始化 — 第 119-127 行**
```python
# 新增：检测多模态数据集
if (
    isinstance(img_path, list)
    and data.get("modality_channels") is not None
):
    self.modality_channels = data["modality_channels"]  # [1, 1]
    self.channels = sum(self.modality_channels)          # 2
```
**作用**：当 `img_path` 是列表（如 `["train/images", "train/long_images"]`）且数据 YAML 含 `modality_channels` 时，启用多模态加载模式。

**(b) 加载多模态图像 — 第 465 行**
```python
# 原代码：img = cv2.imread(path)  # 总是 3ch BGR
# 新增多模态分支：
mod_ch = self.modality_channels[i]  # 该模态的通道数
# 按通道数读取（1ch → cv2.IMREAD_GRAYSCALE, 3ch → cv2.IMREAD_COLOR）
```
**作用**：按 `modality_channels[i]` 指定每个模态的通道数加载图像（如 1ch 灰度），而非固定 3ch。

### 6. `ultralytics/data/loaders.py`
**修改位置**：第 366 行、第 513 行
```python
# LoadStreams 和 LoadScreenshots 类新增：
self.modality_channels = channels

# 加载帧时：
mod_ch = self.modality_channels[i]
```
**作用**：使视频流/屏幕截图推理也支持多模态通道配置。

### 7. `ultralytics/data/augment.py`
**修改位置**：第 2000-2029 行（`__init__`）、第 2142 行（`__call__`）
```python
# __init__ 新增参数：
modality_channels: list[int] | None = None
self.modality_channels = modality_channels

# __call__ 中：
do_reverse = c == 3 or (c > 3 and self.modality_channels and self.modality_channels[0] == 3)
```
**作用**：数据增强时正确处理多模态图像的通道格式（如 1ch 灰度不应做 BGR 反转）。

### 8. `ultralytics/data/dataset.py`
**修改位置**：第 250 行
```python
# YOLODataset 传参新增：
modality_channels=getattr(self, "modality_channels", None)
```
**作用**：将 `modality_channels` 传递给数据增强 Pipeline。

---

## 四、推理支持

### 9. `ultralytics/engine/predictor.py`
**修改位置**：第 166 行
```python
# 推理预处理新增：
mc = getattr(self.dataset, "modality_channels", None)
# 传递给 LetterBox 等预处理
```
**作用**：推理时从数据集配置中获取 `modality_channels`，使预处理能正确处理多模态输入。

### 10. `ultralytics/data/build.py`
**修改位置**：第 429 行
```python
# 构建数据集时读取：
yaml_mc = data.get("modality_channels")
```
**作用**：在 `build_dataloader` 时传递 `modality_channels` 到数据集。

---

## 五、完整文件清单

| 文件 | 操作 | 用途 |
|------|:--:|------|
| `ultralytics/nn/modules/dual_stream.py` | **新建** | 全部自定义模块 |
| `ultralytics/nn/modules/__init__.py` | 修改 | 注册自定义模块 |
| `ultralytics/nn/tasks.py` | 修改 | 模块名称映射 |
| `ultralytics/data/utils.py` | 修改 | img2label_paths + modality_channels 验证 + GFLOPs 修复 |
| `ultralytics/data/base.py` | 修改 | 多模态图像加载 |
| `ultralytics/data/loaders.py` | 修改 | 视频流多模态 |
| `ultralytics/data/augment.py` | 修改 | 多模态数据增强 |
| `ultralytics/data/dataset.py` | 修改 | 传递 modality_channels |
| `ultralytics/data/build.py` | 修改 | 数据集构建 |
| `ultralytics/engine/predictor.py` | 修改 | 推理预处理 |

---

### 11. `ultralytics/utils/torch_utils.py` — GFLOPs 计算修复
**修改位置**：`get_flops()` 第 443-444 行

**原代码**：
```python
p = next(model.parameters())
im = torch.empty((1, p.shape[1], stride, stride), ...)
```

**改为**：
```python
p = next(model.parameters())
ch = getattr(model, 'yaml', {}).get('channels', p.shape[1])
im = torch.empty((1, ch, stride, stride), ...)
```

**作用**：自定义模型（如 DualConv 内部流拆分后首个参数 in_channels=1）能从 `model.yaml['channels']` 获取真实输入通道数（如 2），而非错误地使用 1。修复后 `model.info()` 和 val 输出均能正确显示 GFLOPs。

### 12. `ultralytics/engine/model.py` — model.info() 支持自定义 imgsz
**修改位置**：第 419 行附近（`info()` 方法）

**作用**：`model.info(imgsz=512)` 可将输入尺寸传递给 `get_flops()`，支持非 640 分辨率下的 GFLOPs 计算。

---

## 六、数据集 YAML 格式

修改后支持的数据集配置格式：

```yaml
# 多模态数据集（2 模态，各 1 通道灰度）
modality_channels: [1, 1]
path: ./datasets/debris_sim
train:
  - train/images          # 模态 0：短曝光
  - train/long_images     # 模态 1：长曝光
val:
  - val/images
  - val/long_images
names:
  0: star
  1: debris
```

不带 `modality_channels` 时，退化为标准 YOLO 3ch BGR 行为，向后兼容。
