# Pelican-Sim 1.0 离线微调

在 RISE 根目录执行。训练入口调用同级 `../models/train.py`，复用其 `Pelican-Sim1.0/` 源码、`local/rsi-world:2` 镜像和模型权重。目录不同可以设置 `RISE_MODELS_DIR` 或传 `--models-dir`。数据和权重根目录由 `WORLD_DIR` 指定，默认 `/mnt/nas_48T/RSI/world_sim`。主机需要 Python 3.10+、NumPy 和 Docker，正式训练与上游配置检查还需要 NVIDIA 容器运行环境。

这一步可直接使用机器人轨迹，无需先训练策略。原生 RISE Dynamics 和在线策略入口保持原样。Pelican 微调产物目前还不能直接交给在线策略使用。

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

1. 在训练节点完成 DCP 初始化、整网损失和优化器更新、检查点保存与恢复，检查保留轨迹上的视频误差。
2. 在线条件只能用当前状态和候选动作。需要根据动作预测关节响应并生成骨架，避免使用回放里的未来实测状态。
3. [G2 策略和价值模型](../../docs/g2_policy_value.md)已支持离线 16 维动作与归一化。Pelican 还要拆分画布、对齐动作时间和价值打分帧，并接入在线推理入口。
