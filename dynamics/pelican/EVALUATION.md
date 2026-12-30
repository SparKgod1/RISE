# G2 叠碗三视角离线评测

`evaluate_bowls.py` 比较 Pelican 发布权重和指定训练步的 EMA。该入口只用于单 GPU 推理，需要完整 Pelican 推理环境、足够的空闲显存、已缓存的文本编码器和 ffmpeg。不要把它写进训练启动脚本。

## 评测口径

- 训练清单必须与原始真机划分和仿真快照生成的可用 UUID、长度一致。真机按原始录制时间戳剔除训练片段及同源切片，包括被过滤的短片段。元数据缺失时终止。
- 仿真候选应取自同一批 SimBC 采集的后续组。候选目录保留 `group_00740/episode_.../{data,meta,videos,state.json,dynamic.npz}` 层级。组号必须超过快照最大值，回放、Parquet 和视频文件的 SHA-256 不能与快照或其他候选相同。这里的独立性指轨迹和录制，场景资产仍可相同。
- 默认各取 4 条，每条依据双臂关节首尾位移选择一个运动窗口。两组权重共享首帧、提示词、随机种子、记录的 28 维动作序列和三视角骨架，使用 35 步采样和 guidance 3。后续 RGB 全部置零。该协议使用未来实测关节作为控制条件，只衡量给定动作的视频预测，不能衡量闭环策略成功率。
- 30 Hz 源数据每 4 帧取一帧，首帧加未来 12 帧覆盖 1.6 秒。按视角在编码视频前对第 1 至 12 帧计算 MAE（0–255）、MSE 和 PSNR（dB）。完全一致时 PSNR 记为 null。真机与仿真分开统计，少量运动窗口仅供定性检查。

## 单独运行

在上游 Pelican-Sim1.0 目录和离线推理环境中运行。将 RISE 根目录加入 `PYTHONPATH`。沿用训练时的本地 VAE、Cosmos-Reason1、HF 缓存、离线设置和相机标定。确保关闭 `SMOKE` 和 `COSMOS_SMOKE`，避免跳过权重加载。

```bash
python -m dynamics.pelican.evaluate_bowls \
  --real "$REAL_ROOT" --snapshot "$SIM_SNAPSHOT" \
  --inputs "$SPLIT_AND_RIG_DIR" --manifest "$TRAIN_EPISODES_JSONL" \
  --unseen-sim "$HELDOUT_SIM_ROOT" --output "$NEW_RESULT_DIR" \
  --release "$PRETRAINED_EMA_PT" --checkpoints "$RUN_DIR/checkpoints" \
  --vae "$VAE" --reason "$REASON" --step 1000 --count 4 --stride 4
```

`--inputs` 目录包含训练时的 `real.json` 和 `rig.json`。保存标记必须已到指定步，脚本固定读取该步的 DCP。只接受全新输出目录，其中包含输入副本、逐样本的 `metrics.jsonl` 和同步 MP4。视频从左至右为真值、预训练预测、微调预测。每列上方为头部相机，下方为左腕与右腕。

CPU 单测使用合成数据。实际 DCP 加载与整网推理需要在有空闲资源的节点另行验证。
