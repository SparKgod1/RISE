# G2 离线 Policy 和 Value

以下命令从 `policy_and_value/policy_offline_and_value` 执行。使用 OpenPI 环境，指向一个已验收的 RSI103 joint16 v4 快照。建议在启动 Python 之前确定环境变量。程序加载配置时解析数据路径。

| 配置 | 用途 |
| --- | --- |
| `G2_Pi05_style_training` | 三路当前图像、任务和当前关节状态，学习绝对目标动作 |
| `G2_Policy_offline_release` | 在上述输入中加动作优势条件。无 `action_advantage` 的专家数据按原版逻辑取 +1 |
| `G2_value_release` | 当前帧和下一帧三视角、任务、回合进度及成败标记，学习进度与 TD 价值 |
| `G2_vis_value_release_joint_T` | 用已训练的 Value 计算逐帧价值与动作优势 |

## 关节和图像

- `observation.state` 是当前实测关节位置，`action` 是同帧绝对关节目标，单位为弧度。两者都是左臂 7 维、右臂 7 维、左夹爪、右夹爪。索引 14 和 15 都要保留。关闭 AgileX 增量转换。Pelican 的 28 维条件只用于世界模型。
- 输入相机为 `top_head`、`hand_left`、`hand_right`。模型输入为 224×224。提示词来自当前样本的 `task_index` 和 `meta/tasks.jsonl`。
- 沿用 π0.5 的 50 步动作块和内部 32 维投影。在 30 Hz 下约为 1.67 秒。末尾不足 50 步时重复本回合最后一个动作。Value 在末帧复用当前图像。
- 状态和动作分别按各自的 16 维统计量归一化。每通道计算 `2 * (x - q01) / (q99 - q01 + 1e-6) - 1`，保留超出分位区间的值。分位跨度小于 0.0001 rad 时改用该通道的实际极值，依然过小时使用均值 ±0.001 rad。Policy 先把归一化后的 16 维状态编码到指令中，再将状态和动作尾部补零至 32 维。输出按动作统计量反归一化，返回 `[50, 16]`。
- Value 共享同一套数据处理。保留发布版的视觉价值头、`loss_action_weight=0`、`discrete_state_input=False`、`p_mask_ego_state=1`、γ=0.995 和目标网络更新系数 0.01。它不回归 16 维动作。沿用原版依据路径中 `fail`、`infer` 和 `success` 判断失败的规则。混合成败的回合需要另行提供可靠标签。
- 推理用 `create_trained_policy` 加载同名 G2 配置和训练检查点。传入 `images`、16 维原始 `state` 和 `prompt`，也可在创建时指定 `default_prompt`。归一化文件随训练检查点保存在 `assets/g2_joint16/norm_stats.json`。用相同统计量还原夹爪并按机器人限位执行。

模型预处理需要 Kornia，打分脚本导入时需要 Matplotlib。若复用旧镜像，请核对 [pyproject.toml](../policy_and_value/policy_offline_and_value/pyproject.toml) 的运行依赖和 Transformers 4.53.2 的 OpenPI 补丁。数据检查本身无需模型权重。

## 仅做 CPU 检查

```bash
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RISE_G2_DATASET="$(realpath -e /path/to/ready/batch)"
export RISE_G2_ASSETS=/path/to/writable/norms/unique-snapshot
python scripts/compute_g2_norm_stats.py --dataset "$RISE_G2_DATASET" --assets-dir "$RISE_G2_ASSETS"
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu RISE_G2_TEST_SAMPLE=1 \
  python -B -m unittest discover -s tests -p test_g2.py -v
```

统计脚本只依赖 NumPy 和 PyArrow。使用单个训练快照，按原加载器规则跳过不足 100 帧的回合，每帧只统计一次。脚本不读取视频、不重复计算末尾补帧，拒绝覆盖已有文件。输出为 `$RISE_G2_ASSETS/g2_joint16/norm_stats.json`。默认训练使用 `split=all`。若要独立评估，先按回合分开训练集和验证集，仅从训练集生成统计量，两边共用。

测试需 OpenPI 环境。真实样本测试会解码少量视频并使用缓存的 `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`（默认缓存根目录为 `~/.cache/openpi`）。不设置 `RISE_G2_TEST_SAMPLE` 时仅运行合成样本测试。推理测试用固定动作替代网络，没有训练或加载整网权重。

## 训练节点上的使用顺序

下面只列出训练节点命令。先设好上述两个路径、`PYTHONPATH`、GPU 数量 `NPROC`、输出目录 `RUNS` 和含 `model.safetensors` 或 `model.pt` 的 π0.5 初始权重目录 `PI05_CKPT`。请使用新的实验目录。

```bash
torchrun --standalone --nproc_per_node="${NPROC:?}" scripts/train_pytorch.py G2_value_release \
  --exp_name g2-value --pytorch_weight_path "${PI05_CKPT:?}" --checkpoint_base_dir "${RUNS:?}"
```

普通模仿学习可直接使用 `G2_Pi05_style_training`。使用带优势条件的策略时，如需区分好坏动作，先完成 Value 训练和打分。原版打分脚本会写入数据集的同级目录。对只读采集快照，先在独立可写目录复制元数据与 Parquet，并链接视频。设定 `VALUE_CKPT` 为 Value 的具体步数目录，`LABEL_WORK` 为路径不含空格的新目录。

```bash
mkdir -p "${LABEL_WORK:?}/g2"
cp -r "$RISE_G2_DATASET/meta" "$RISE_G2_DATASET/data" "$LABEL_WORK/g2/"
ln -s "$RISE_G2_DATASET/videos" "$LABEL_WORK/g2/videos"
RISE_G2_DATASET="$LABEL_WORK/g2" python examples/label_frame_value.py \
  --config_name G2_vis_value_release_joint_T --ckpt_dir "${VALUE_CKPT:?}" --split all --no-with_vis

RISE_G2_DATASET="$LABEL_WORK/g2_w_adv" torchrun --standalone --nproc_per_node="${NPROC:?}" \
  scripts/train_pytorch.py G2_Policy_offline_release --exp_name g2-policy \
  --pytorch_weight_path "${PI05_CKPT:?}" --checkpoint_base_dir "${RUNS:?}"
```

检查打分后每个回合的帧数和 `action_advantage` 列。打分仅增加标签，继续使用原训练集的统计量。以上步骤不需要先训练 Pelican。在线生成还需要与 G2 动作和三视角时序匹配的世界模型。

## 在线回放的接口边界

使用单任务快照，环境和 Actor 均需能读取同一份 `RISE_G2_DATASET` 与 `RISE_G2_ASSETS`。相对原版 `rl_release.yaml`，G2 对应的 Hydra 配置项如下。

```text
algorithm.policy_config_name=G2_Policy_offline_release
actor.model.action_dim=16
actor.model.openpi.reward_model_config=G2_value_release
```

这里的 `actor.model.action_dim` 配置环境与日志概率宽度，经插值传给 `openpi.action_env_dim`。OpenPI 网络本身仍使用 32 维。Actor 在加载时核对检查点和数据集的状态、动作分位数。回放时只用已归一化状态的前 16 维重新编码提示词，保留两个夹爪。

当前在线环境用已输出动作块的最后一条绝对目标近似下一状态。这个近似会忽略跟踪误差与接触延迟。它不读取未来实测关节。测试覆盖顺序加载、提示词及归一化转换，不包含整网和机器人执行。

这些配置项仅覆盖策略和价值接口。原生 LTX 还需匹配 G2 的世界模型权重及 16 通道动作极值，不能把 Policy 的分位数当作 LTX 极值。Pelican 的条件预测、三视角拆分、价值打分及下一轮策略输入见 [G2 在线推理与 CPU 检查](../dynamics/pelican/ONLINE.md)。
