# G2 三视角 Pelican 在线服务

RISE 的 OpenPI 与 Pelican 的 Cosmos 环境依赖不同。服务进程常驻加载一套 Pelican，策略进程通过同一台主机的私有 Unix socket 发送当前三张 RGB、估计姿态序列、任务指令和时间间隔。每个请求独立，从当前图像开始。服务不访问训练数据和未来观测。请使用同一用户、私有目录和新 socket 路径。多机部署时每台运行 Rollout 的主机需要本地服务。

## 一次性导出标定

从 RISE 根目录执行，使用安装了 NumPy、SciPy 和 OpenUSD 的 Python 环境。环境目录与 [离线转换](README.md) 一致。输出放仓库外。`state.json` 仅提供初始化时的固定躯干与头部角度。更换机器人、相机或姿态后重新导出。

```bash
export RISE_ROOT="$PWD"
export IPC_DIR="$(mktemp -d)"
PYTHONPATH="$RISE_ROOT/dynamics" python -m pelican.rig \
  --environment "$G2_ENVIRONMENT" --initial-pose "$INITIAL_STATE_JSON" --output "$IPC_DIR/rig.json"
```

## 完整服务

在独立的推理 GPU 上运行。使用 Pelican-Sim1.0 的 Python 环境、Cosmos-Reason1 缓存、Wan2.1 VAE 和从多视角实验导出的 EMA .pt。指定的 `PELICAN_ROOT` 为上游源码根目录。DCP 目录需先按上游说明转换，发布的基础权重不代表 G2 微调权重。

```bash
cd "$PELICAN_ROOT"
export PYTHONPATH="$RISE_ROOT/dynamics:$PWD:$PWD/packages/cosmos-oss:$PWD/packages/cosmos-cuda:$PWD/packages/cosmos-gradio${PYTHONPATH:+:$PYTHONPATH}"
HF_HUB_OFFLINE=1 python -B -m pelican.serve --rig "$IPC_DIR/rig.json" \
  --socket "$IPC_DIR/pelican.sock" --checkpoint "$PELICAN_EMA" --vae "$WAN_VAE"
```

默认使用上游 ActionInjectInferencePipeline，state_t=4、35 步、guidance=3。每段 13 帧，只有首帧作为条件，后续 12 帧由模型生成。动作视频与当前 RGB 都按训练读取器的 mv_fill 布局缩放。480×640 画布的上 320 行为头部，下 160 行分别为左腕与右腕。连续片段使用上一段的最后一帧，不重复打分。末段只在窗口内部重复最后一个动作。

按 30 Hz 解释 G2 绝对目标。当前实测姿态位于 t=0，采用一步跟踪近似，指令 i 估计时刻 i+1 的关节姿态。夹爪限制在 [-0.785, 0] rad，按 RSI103 双臂比例换算驱动轴，远端被动指节近似中立。仅适用于固定躯干、固定头部的仿真标定，不估计接触导致的迟滞。间隔 2 时使用目标索引 1、3、…、49，对应 15 Hz 的 25 张预测画布。13 帧窗口保留 12、12、1 个预测帧。

## 低资源检查

服务加 `--cpu-probe --once` 后只处理一个检查请求。此模式严格加载 Pelican 发布权重的前两个 MoE 块、一个 VACE 提示块、动作编码器、输出层以及完整 Wan VAE。使用 32×48 像素、零文本上下文和单次 Euler 更新，无 CFG。它用于检查条件构造、张量、编解码及跨进程传输，不能评价视频质量。正式客户端拒绝连接检查模式。单元测试可在 RISE 根目录运行 `python -B -m unittest discover -s dynamics/pelican`。

## 不启动训练的端到端验证

从 RISE 根目录执行 [check_online.sh](check_online.sh)。需要上面导出的标定、单任务 30 Hz 的 [G2 数据与分位数](../../docs/g2_policy_value.md)、本地 tokenizer 以及 Pelican 基础权重。两个容器从本地镜像启动，禁止访问网络与 GPU，分别限 1 核和 5 GiB、1 核和 3 GiB 内存。使用一次性 socket。默认使用 `local/rsi-world:2` 与 `local/openpi-train:pi05-bowl`，可用 `PELICAN_IMAGE`、`OPENPI_IMAGE` 指定兼容镜像。

```bash
export G2_RIG="$IPC_DIR/rig.json"
export PALIGEMMA_TOKENIZER=/path/to/paligemma_tokenizer.model
export RISE_G2_DATASET=/path/to/one/g2/snapshot
export RISE_G2_ASSETS=/path/to/norms
export PELICAN_ROOT="$PWD/../models/Pelican-Sim1.0"
export WORLD_DIR=/mnt/nas_48T/RSI/world_sim
bash dynamics/pelican/check_online.sh
```

默认读取 `$WORLD_DIR/checkpoints/Pelican-Sim-1.0/model_ema_bf16.pt` 和 `$WORLD_DIR/checkpoints/Wan2.1_VAE.pth`，可用 `PELICAN_EMA`、`WAN_VAE` 覆盖。OpenPI 镜像如果缺少 kornia、matplotlib，可设置 `OPENPI_EXTRA` 为安装了它们的兼容 Python 包目录。验证时外挂了 kornia 0.8.1 和 matplotlib 3.10.1，镜像内 Python 为 3.11。

这个检查使用随机初始化的缩小版 π0.5 Policy 和 Value，视觉与语言网络各两层，动作去噪两步。读取指定轨迹第一行的 `observation.state` 和三路视频首帧，不读取专家动作或未来状态。Policy 输出 50 个 16 维绝对目标，Pelican 按 28 维条件生成 25 张预测画布。三视角各自恢复原宽高比并补边至 224×224。Value 依次计算当前帧和 25 个未来帧，默认优势为未来分数均值减当前分数，乘 5 后截断至 [-1, 1]。第 2、4、…、50 控制步分别记录一次相对初始帧的分差，其余为零。第 50 步更新图像与归一化状态并重新生成状态提示词。第二次 Policy 预测使用更新后的观测。

成功时，JSON 中的 `commands` 和 `next_commands` 均为 [1, 50, 16]，`scores_including_anchor` 为 [1, 26]，`reward_steps` 为 [1, 50]。此检查不衡量任务成功率，输出不能用于控制机器人。

## 使用配套权重的单次推理

在 OpenPI / RLinf 环境中，从 RISE 根目录执行。与 Pelican 服务共享同一 socket 路径。分开使用推理 GPU，服务端不加 `--cpu-probe`。Policy 和 Value 都使用包含 `model.safetensors` 的 PyTorch 步数目录。Policy 的 assets 与 `RISE_G2_ASSETS` 中的状态、动作分位数应一致。缺少模型参数时会中止。还需预先缓存 PaliGemma tokenizer。

```bash
export RISE_ROOT="$PWD"
export OFF="$PWD/policy_and_value/policy_offline_and_value"
export ON="$PWD/policy_and_value/policy_online"
export PYTHONPATH="$OFF/src:$OFF/mini_lerobot/src:$ON:$PWD/dynamics${PYTHONPATH:+:$PYTHONPATH}"
export RISE_G2_POLICY_CKPT=/path/to/g2_policy/step
export RISE_G2_VALUE_CKPT=/path/to/g2_value/step
export RISE_PELICAN_SOCKET="$IPC_DIR/pelican.sock"
python -B "$ON/examples/embodiment/infer_g2_pelican.py" --episode 0
```

[推理入口](../../policy_and_value/policy_online/examples/embodiment/infer_g2_pelican.py) 调用 RLinf 的 `predict_action_batch`，不创建优化器、Ray 集群或机器人连接。需要使用现有在线学习框架时，配置为 `rl_release` 加 Hydra 覆盖项 `+g2=pelican`，见 [配置文件](../../policy_and_value/policy_online/examples/embodiment/config/g2/pelican.yaml)。每台 Rollout 节点都要能访问本地的服务和以上环境变量。服务串行处理每个样本，默认一次请求超时 1800 秒。配置保留上游专家数据混合逻辑，单次推理入口始终使用 Policy 采样。

## 回归测试

设置上述 Python 路径、数据和归一化目录后，在 OpenPI 环境执行以下命令。若额外设置 `RISE_G2_TEST_SOCKET` 指向一个新启动的 `--cpu-probe --once` 服务，测试还会通过 RLinf 的 EnvOutput 和 RoborlEnv.chunk_step 检查完整回路，并在固定随机种子下比较原始专家标签与清零标签对应的预测动作。

```bash
CUDA_VISIBLE_DEVICES=-1 JAX_PLATFORMS=cpu TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 \
  RISE_G2_TEST_SAMPLE=1 python -B "$ON/examples/embodiment/test_g2_pelican.py"
```
