# G2 叠碗三视角数据

本入口对应 12 月 25 日 22:20 固定仿真快照和 Bowl V0.3 交付包的五组真机训练记录。训练的目标是给定当前观测、指令、关节变化和动作骨架，微调 Pelican 的视频预测。这里使用轨迹中已经记录的动作条件，不需要先训练 Policy 或 Value。

## 准备输入

在 RISE 根目录使用具备 OpenUSD、NumPy 和 SciPy 的 CPU 环境。给 `REAL_MANIFEST` 指定原交付包的 `models/bowl_stack/assets/data_manifest.json`，`ENVIRONMENT` 指向 Real2Sim2Real-refactor 的 `environment`。所有输出都使用新目录。数据、标定和训练结果保存在仓库外。

```bash
python -B -m dynamics.pelican.bowl_inputs --environment "$ENVIRONMENT" \
  --manifest "$REAL_MANIFEST" --output "$INPUTS"
```

- 按 `records` 里的 `split=train`、数据集名、片段编号和长度取 393 条。目录内另有其他片段。只提取训练索引和标定参数。不要把同目录的验证片段、其他任务或旧版 224 像素动作图加入训练。
- 仿真使用 `snapshot.json` 中的 545 条 SimBC、526 条 DAgger 和 70 条 F2S。检查状态文件、动态关节和 Parquet 摘要。裁剪后 `dynamic.npz` 的首行对应片段第 0 帧，最后一行是执行后的状态。用原始 `source_frame_index` 检查片段起止和连续性，逐帧比对 14 个臂关节。
- 真机使用同帧 `observation.state` 的双臂和夹爪，按实测固定姿态补头腰关节，采用与在线推理相同的被动指节近似。复用 G2 的 USD 关节链、相机安装位姿、内参与畸变。标定来自 data1208，其他批次需抽查头部姿态和腕部偏移。
- 两类数据各自生成 28 维动作、三路 RGB 副本和三路白底骨架。以 G2 关节原点画线，颜色区分夹爪开闭。关节中心和夹爪接触点的位置不同。原始腕部图像与头部图像的尺寸也不同，读取器将它们与对应骨架分别缩放拼到 640×480 画布。

## 在离线节点转换和训练

复制上一步生成的两个 JSON 到节点可读的 `INPUTS`。设置 `REAL` 为五组真机目录的共同父目录，`SIM` 为含 `snapshot.json` 的快照根目录。使用镜像内的 PyAV、OpenCV、PyArrow、SciPy 和带 libx264 的 FFmpeg。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/opt/venv/bin/python
"$py" -B -m dynamics.pelican.prepare_bowls --real "$REAL" --sim "$SIM" \
  --inputs "$INPUTS" --output "$DATA" --workers 32
"$py" -B -m dynamics.pelican.preview_bowls "$DATA/episodes.jsonl" "$RUN/preview.jpg"
"$py" -B dynamics/pelican/train_node.py --data "$DATA/episodes.jsonl" \
  --init-dcp "$INIT_ITER" --vae "$WAN_VAE" --reason "$COSMOS_REASON" \
  --extra-python "$EXTRA_PYTHON" --output "$RUN/train" --nproc 8 --steps 4
```

先创建 `RUN` 目录，确保 `DATA`、`RUN/train` 和核验图尚不存在。可先在另一个新目录用 `--per-source 1 --workers 8` 每组各转一条。`audit.jsonl` 记录成功、失败和短片段，失败或缺组时不发布训练清单。检查叠图时按行看来源，三列分别为头部、左腕、右腕。训练的 RGB 和骨架分开读取，叠图只供核验。初始化权重与离线扩展见[训练入口说明](README.md#在单个-hpc-容器内运行)。

## 短程核验

真机 `bowl_rand_lerobot` 第 20、48 号只有 1、5 帧，无法构成 13 帧窗口。实际训练池含 391 条真机片段（160,497 帧）与 1,141 条仿真片段（499,812 帧）。三路骨架在绘制时逐帧检查，均有非白像素。这个检查只能排除全白图，无法衡量像素偏差或接触精度。

在单节点 8 张 H200 上从发布权重初始化。优化器中动作模块有 1,279,699,968 个参数，主干有 9,575,826,432 个参数，基础学习率分别约为 3.05e-5 和 3.05e-6。每卡每步采一个 13 帧窗口。按原生 DistributedSampler（seed 0）复算，前四步覆盖真机 11 窗口、仿真 21 窗口。32 个窗口对应的片段全部出现在动作文件额外读取记录中，另有 16 个片段被读取，统计训练量时排除预取。日志未见解码重试。

四步 loss 依次为 0.0903、0.1082、0.0625、0.0590。第 4 步模型和初始 DCP 的 3,142 个名称一致，抽查动作编码器与动作分支四个矩阵，共有 122,083 个数值变化。优化器、调度器和训练器均记录到第 4 步。尚未完成 100 步预热，也未验证断点续训、保留场景上的预测质量或策略收益。
