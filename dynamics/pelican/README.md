# Pelican-Sim 1.0 离线微调

在 RISE 根目录执行。训练入口调用同级 `../models/train.py`，复用其 `Pelican-Sim1.0/` 源码、`local/rsi-world:2` 镜像和模型权重。目录不同可以设置 `RISE_MODELS_DIR` 或传 `--models-dir`。数据和权重根目录由 `WORLD_DIR` 指定，默认 `/mnt/nas_48T/RSI/world_sim`。主机需要 Python 3.10+、NumPy 和 Docker，正式训练与上游配置检查还需要 NVIDIA 容器运行环境。

这一步可直接使用机器人轨迹，无需先训练策略。完成多视角微调后，将 DCP 导出为 EMA .pt，见 [Pelican 在线服务](ONLINE.md)。

## 用已有示例检查

```bash
cd '/home/ubuntu/proj/RSI/world  model/RISE'
data="${WORLD_DIR:-/mnt/nas_48T/RSI/world_sim}/data/pelican-demo/episodes.jsonl"
python3 -B dynamics/pelican/train.py --data "$data" --dry-run
python3 -B dynamics/pelican/train.py --data "$data" --check-batch
```

- 默认 `pelican-mv` 使用头部、左腕、右腕，13 帧组成 480×640 画面，按 1、2、4 帧的间隔采样。加入 `--single-view` 切换为 `pelican`，仅头部，93 帧。
- 指定数据后会检查每条记录的路径、最少帧数、文本、骨架文件及有限的 `[T,28]` 动作。单个清单的输入文件都应在清单目录内，使用绝对路径。移动目录后需要重建清单。
- `--dry-run` 调用上游 Cosmos 生成训练配置。省略 `--data` 时只检查环境、配置和权重路径。
- `--check-batch` 在无 GPU 的离线容器中读取首条数据的一个窗口，检查 RGB、动作视频和动作张量，再从发布权重按需读取 ActionEncoder，验证前向及梯度。上限 2 核、6 GiB 内存。探针用编码输出的均方值，不计算整网视频生成损失，也不更新或保存权重。
- 不依赖 GPU 的单元测试可以用 `python3 -B -m unittest discover -s dynamics/pelican -v` 运行。

## 将 G2 仿真轨迹转换为 Pelican 数据

目前支持 RSI103 成对的 `ready` 和 `replay`，30 Hz、LeRobot joint16 v4、原始三路相机。需要 NumPy、SciPy、PyArrow、OpenCV、OpenUSD Python 绑定和带 libx264 的 FFmpeg。示例使用本机 WAM 环境，输出目录必须尚不存在。

```bash
batch=batch_20261219_1633
archive=/mnt/nas_48T/RSI/data_gen
out="$(mktemp -d)/g2"
PXR_WORK_THREAD_LIMIT=2 OPENBLAS_NUM_THREADS=1 /home/ubuntu/miniconda3/envs/WAM/bin/python -B \
  dynamics/pelican/prepare_g2.py --episode 0 \
  --dataset "$archive/ready/$batch" --replay "$archive/replay/$batch" \
  --environment /home/ubuntu/proj/RSI/Real2Sim2Real-refactor/environment \
  --output "$out"
data="$out/episodes.jsonl"
python3 -B dynamics/pelican/train.py --data "$data" --check-batch
python3 -B dynamics/pelican/train.py --data "$data" --dry-run
```

去掉 `--episode 0` 会转换整个快照。正式数据请使用持久存储，预留三路 RGB 副本和三路骨架视频的空间。只读解析一次快照，逐帧核对回放状态，全部成功后发布新目录。每条记录至少需要 13 帧，单视角训练至少需要 93 帧。

- `observation.state` 与拍照时刻对齐。左七关节、右七关节、左右夹爪映射为左右各 14 维。每侧保留七关节弧度，夹爪按原生角度 -0.785 到 0 映射为开度 1 到 0，六个灵巧手位置补零。动作差分和缩放由上游读取器处理。
- 通过 `source_frame_index` 读取同帧全身关节，使用 G2 USD 关节链、`effective_mounts.json` 和相机内参与畸变投影。骨架线段和夹爪颜色采用简化画法，开度 0.5 为闭合颜色阈值。换标定、相机裁切或真实机器人时需重新检查投影。只有 joint16 或 RGB 无法完整还原这套相机轨迹。

## 正式训练

以下命令会启动全参数微调。先在有足够显存、主机内存和磁盘的训练节点检查数据，显式指定目标总步数、进程数和实验目录。

```bash
python3 -B dynamics/pelican/train.py --data "${data:?}" --steps "${STEPS:?}" \
  --nproc "${NPROC:?}" --output "${RUN_DIR:?}"
```

上游 `finetune.sh` 首次会把发布权重转换为 DCP，单独这一项约需 70 GB 磁盘。动作模块学习率约 3.05e-5，其余参数使用十分之一，预热 100 步，默认每 1000 步保存。重用同一实验目录时检查上游的恢复记录，单视角和多视角分目录。短步检查不保证产生可恢复的训练检查点。

## 上线前还要验证

1. 验证从检查点恢复时各卡优化器状态、学习率和迭代数的连续性，检查保留轨迹上的视频误差。
2. 用保留轨迹验证在线一步跟踪近似和被动指节投影，尤其是接触阶段。
3. [G2 策略和价值模型](../../docs/g2_policy_value.md)已支持离线 16 维动作与归一化。正式评估需要配套的 G2 Policy、Value 和三视角 Pelican 权重。

## 在单个 HPC 容器内运行

[train_node.py](train_node.py) 直接调用镜像内的 Pelican-Sim1.0 并使用单机 torchrun。适用于已分配 GPU 的离线训练容器，无需嵌套 Docker。运行前将转换清单里的所有绝对路径改为训练节点可见的路径。使用原始 EMA、Wan VAE 和完整的 Cosmos-Reason1-7B 快照。后者同时用于视频条件文本编码器和离线 Qwen 分词器。示例从 RISE 根目录执行。

```bash
node=(/opt/venv/bin/python -B dynamics/pelican/train_node.py
  --data "$EPISODES" --ema "$PELICAN_EMA" --vae "$WAN_VAE"
  --reason "$COSMOS_REASON" --nproc 8)
if [[ -n "${EXTRA_PYTHON:-}" ]]; then node+=(--extra-python "$EXTRA_PYTHON"); fi
"${node[@]}" --output "$NEW_RUN/config_check" --dry-run
"${node[@]}" --output "$NEW_RUN/train" --steps 4
```

`--ema` 仅用于可信的发布权重。训练前入口复用 Pelican 的张量映射，按 Torch 2.6 支持的单进程 `dcp.save` API 写入 `train/init_dcp/iter_000000000`，校验名称、形状和类型，再交给 `finetune.sh`。直接对 `.pt` 调用镜像自带的转换脚本会因 `no_dist` 参数报错。已有初始化权重时，把示例中的 `--ema "$PELICAN_EMA"` 换成 `--init-dcp "$INIT_ITER"`，指向含 `model/.metadata` 的迭代目录。此模式只加载模型和 EMA，优化器、调度器和步数从头开始。`--dry-run` 不转换或加载模型。

默认上游路径为 `/wm/pel`，可用 `--pelican` 指定。镜像 `rise-dynamics:smoke-b62b397bf21a` 的 `/wm/flash` 含 FlashAttention 2.6.3，需用 `--extra-python` 补充同一 Torch 2.6.0+cu126 / Python 3.12 环境的 Transformer Engine 1.12.0 及其 Torch、CUDA 扩展。上游配置导入时也会检测可见 GPU。每次指定新的输出目录，避免隐式恢复。完整检查点与初始 DCP 需要数百 GB 空间。

默认 13 帧三视角、每卡 1 个窗口、全参数更新，禁用在线下载和 W&B 联网。训练日志在 `train/node.log`，模型与训练状态在 `train/pelican_sim/finetune/g2-mv/checkpoints`。短跑在目标步保存一次，超过 1000 步还会做间隔保存。入口检查 latest 指针、模型、优化器、调度器和训练器的 DCP 元数据与分片。该检查仅验证文件结构。使用短跑判断流程能否执行，模型效果需要更长训练与独立的验证集。

### 叠碗短程验证

在单节点 8 张 H200 上，将 15 条 G2 仿真轨迹（共 5315 帧）作为训练池。每步全局采样 8 个窗口，4 步共 32 个窗口，不能视为遍历了所有帧。使用上述镜像和离线扩展，先单独转换 EMA，再将初始 DCP 交给原生 `finetune.sh`。模型与 EMA 均无缺失键、多余键或形状冲突。四步日志损失依次为 0.0943、0.0414、0.0499、0.0617。回读第 4 步检查点，优化器、调度器和训练器步数均为 4，动作编码器和动作分支的四个抽查矩阵均发生更新。此验证仍在 100 步预热期，未验证断点续训或视频预测质量。
