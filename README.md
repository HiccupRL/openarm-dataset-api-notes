# OpenArm Dataset API 典型用法

本文是对 OpenArm Dataset API 的实践向说明，主要依据官方文档：

- API 文档：https://docs.openarm.dev/dataset/api/
- PyPI 包：https://pypi.org/project/openarm-dataset/

## 1. 安装与数据目录假设

安装包名是 `openarm_dataset`：

```bash
pip install openarm_dataset
```

一个 OpenArm dataset 根目录通常包含：

```text
dataset_root/
  metadata.yaml
  episodes/
    0/
      obs/
      action/
      cameras/
```

`Dataset(path)` 是顶层入口。它是一个轻量句柄：初始化时主要读取 `metadata.yaml`，不会急切加载所有 parquet 或 JPEG。

```python
import openarm_dataset

ds = openarm_dataset.Dataset("/path/to/dataset_root")
print(ds.num_episodes)
print(ds.camera_names)
print(ds.meta.tasks)
```

## 2. 读取元数据：先理解任务、episode 和设备

元数据决定后续索引和字段解释。最常看的字段：

```python
print(ds.meta.version)
print(ds.meta.operator)
print(ds.meta.location)
print(ds.meta.tasks)
print(ds.meta.episodes)
print(ds.meta.num_episodes)

equipment = ds.meta.equipment
print(equipment.id, equipment.version)
print(list(equipment.embodiments))
print(list(equipment.perceptions.cameras))
print(ds.meta.frequencies.action)
print(ds.meta.frequencies.cameras)
```

实践建议：先检查 `meta.episodes[i]["success"]` 和 `task_index`，再决定训练/评估是否只使用成功轨迹。

## 3. 读取状态观测：`load_obs`

`load_obs(episode_index)` 返回 `dict[str, pandas.DataFrame]`。key 通常类似：

- `arms/right/qpos`
- `arms/right/qvel`
- `arms/right/qtorque`
- `arms/left/qpos`
- `lifter/elevation`

每个 DataFrame 的列是关节名。OpenArm 机械臂通常是：

```text
joint1, joint2, joint3, joint4, joint5, joint6, joint7, gripper
```

示例：

```python
obs = ds.load_obs(0)
right_qpos = obs["arms/right/qpos"]

print(right_qpos.shape)
print(right_qpos.columns.tolist())
print(right_qpos.index.dtype)  # 默认 datetime64[ns]
```

如果需要和其他系统按 Unix 秒对齐：

```python
obs_unix = ds.load_obs(0, use_unixtime=True)
print(obs_unix["arms/right/qpos"].index.dtype)  # float64
```

如果需要低通平滑：

```python
obs_smooth = ds.load_obs(0, cutoff=1.0)
```

或者设置默认平滑参数：

```python
ds.set_smoothing(1.0)
obs = ds.load_obs(0)
```

## 4. 读取动作：`load_action`

`load_action` 和 `load_obs` 签名相同，也返回 `dict[str, DataFrame]`。在 0.3.0 数据格式中，机械臂 action 主要保存 `qpos`。

```python
action = ds.load_action(0, use_unixtime=True)
print(sorted(action.keys()))

target_right_qpos = action["arms/right/qpos"]
print(target_right_qpos.head())
```

典型用途：

- behavioural cloning：用 `obs[t] -> action[t]` 建监督数据；
- latency/对齐分析：比较 obs 与 action 的时间索引；
- 控制回放：把 action qpos 当作目标轨迹。

## 5. 读取相机流：懒加载 JPEG

相机接口是懒加载的。`load_camera`/`load_cameras` 返回 `Camera`，图片不会立刻解码。

```python
cams = ds.load_cameras(0)
head = cams["head"]

print(head.num_frames)
print(head.load_timestamps())

frame = head.get_frame(0)
print(frame.timestamp)
img = frame.load()  # numpy.ndarray, shape: (H, W, 3), dtype: uint8
print(img.shape, img.dtype)
```

实践建议：训练时不要一次性 `.load()` 全部图像；保留 `Frame` 句柄，在 batch 采样时按需解码。

## 6. 统一采样多模态数据：`sample`

`Dataset.sample(hz, episode_index)` 会把 obs、action、camera 对齐到固定频率网格，返回 `list[Sample]`。

```python
samples = ds.sample(hz=30, episode_index=0)
s = samples[0]

print(s.timestamp)
print(s.obs["arms/right/qpos"].shape)       # (8,)
print(s.action["arms/right/qpos"].shape)    # (8,)
print(s.cameras["head"].timestamp)
img = s.cameras["head"].load()
```

核心机制：

- 输出时间范围会裁剪到所有流的共同时间交集；
- 每个模态按时间戳查找对应元素；
- `Sample` 同时支持属性访问和 mapping 访问：`s.timestamp` 与 `s["timestamp"]` 等价。

典型用途：

- 训练 VLA / imitation learning 数据管线；
- 把异步机械臂状态、动作、相机帧对齐成固定 FPS；
- 生成 LeRobot 兼容格式前进行 sanity check。

## 7. 校验数据：`validate`

`validate` 会遍历每个 episode 的 obs/action parquet，并通过 parquet column statistics 检查 null。

```python
errors = []
ok = ds.validate(on_error=errors.append)
print(ok)
print(errors)
```

注意：官方文档说明当前实现只检查 null；它不保证 schema、时间单调性或文件完整性。因此严肃训练前还应自行检查：

- 每个时间索引是否单调递增；
- obs/action/camera 的时间跨度是否重叠；
- 每个 episode 是否有缺失 camera；
- 关节列顺序是否与模型输入假设一致。

## 8. 写出或转换格式：`write`

写出 OpenArm 原生格式：

```python
ds.write("/path/to/output_openarm")
```

转换为 LeRobot v2.1：

```python
ds.write(
    "/path/to/output_lerobot",
    format="lerobot_v2.1",
    fps=30,
    train_split=0.8,
    smoothing_cutoff=1.0,
    success_only=True,
)
```

转换 LeRobot v2.1 时需要 `ffmpeg` 在 `PATH` 中，因为相机会编码为 MP4。输出结构包括：

```text
data/chunk-XXX/episode_XXXXXX.parquet
videos/chunk-XXX/observation.images.<cam>/episode_XXXXXX.mp4
meta/info.json
meta/episodes.jsonl
meta/episodes_stats.jsonl
meta/tasks.jsonl
meta/stats.json
```

## 9. 命令行工具

安装包后可用：

```bash
openarm-dataset-validate <input>

openarm-dataset-convert <input> <output> \
  --format lerobot_v2.1 \
  --fps 30 \
  --smoothing-cutoff 1.0 \
  --train-split 0.8 \
  --success-only
```

## 10. 最小训练数据抽取模式

下面是一个常见的抽取逻辑：把每个 episode 采样到 30 Hz，只保留成功轨迹，并按需解码图像。

```python
import openarm_dataset

ds = openarm_dataset.Dataset("/path/to/dataset_root")

for ep_idx, ep in enumerate(ds.meta.episodes):
    if not ep.get("success", False):
        continue

    for sample in ds.sample(hz=30, episode_index=ep_idx):
        state = sample.obs["arms/right/qpos"]
        action = sample.action["arms/right/qpos"]
        image = sample.cameras["head"].load()

        # feed state, image -> action into your training pipeline
```

## 11. 关键注意点

- `Dataset` 是目录树句柄，不是内存数据集；大数据读取成本发生在 `load_*` 和 `Frame.load()`。
- 默认时间索引是 `datetime64[ns]`；跨系统对齐时优先用 `use_unixtime=True`。
- 0.3.0 obs 会把 arm `state.parquet` 展开成 `qpos/qvel/qtorque`；action 通常只有 `qpos`。
- 相机 `Frame` 是懒加载句柄，不是图像数组。
- `sample` 是最省心的多模态对齐入口，但会物化成 list；超大 episode 可能需要自己用 `Sampler().sample(...)` 迭代。
- LeRobot 转换依赖 `ffmpeg`，并且 `success_only=True` 会丢弃失败 episode。
