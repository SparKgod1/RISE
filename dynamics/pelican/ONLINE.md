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
