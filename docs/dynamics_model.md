# Dynamics Model

For Pelican-Sim 1.0 and G2 data, see [Pelican fine-tuning](../dynamics/pelican/README.md).

## G2 bowl fine-tuning with Pelican-Sim 1.0

Use the [G2 bowl data preparation guide](../dynamics/pelican/BOWLS.md) and [single-node launcher](../dynamics/pelican/train_node.py). A 200-step run from the released EMA weights used the three-view training set of 391 real and 1,141 simulated clips. Each of eight H200 GPUs sampled one 13-frame window per step. The global batch was eight windows. The optimizer warmed up for 100 steps, then decayed the learning rate over the remaining 100 steps.

Mean training loss on rank 0 fell from 0.0609 over steps 1–20 to 0.0255 over steps 181–200. The run logged no decoding retries. The checkpoint matched all 3,142 initial model and EMA keys. Four sampled action matrices changed, and the optimizer, scheduler and trainer each reported step 200. Held-out video quality, policy performance and resuming training remain untested.

### Single-node throughput test

[The G2 benchmark](../dynamics/pelican/speed_bowls.py) starts each profile from the same Pelican-Sim 1.0 initialization. Run from the RISE root inside the offline training image. Use a new persistent `OUTPUT` for logs and training checkpoints, and a separate, new `SCRATCH` directory on node-local storage. Reserve about 420 GB locally for cached inputs, weights and temporary trial checkpoints, and about 950 GB of shared storage for the 10k run.

```bash
/opt/venv/bin/python -Bu -m dynamics.pelican.speed_bowls \
  --data "$DATA/episodes.jsonl" --init "$INIT_ITER" \
  --vae "$WAN_VAE" --reason "$COSMOS_REASON" --extra-python "$EXTRA_PYTHON" \
  --output "$OUTPUT" --scratch "$SCRATCH" --train-10000
```

Omit `--train-10000` to run only the three timing trials. They still perform real optimizer updates. On one 8×H200 node, each trial used FSDP across eight GPUs, one 13-frame window per GPU, the same 1,532-clip split, and strides 1, 2 and 4 with probabilities 0.5, 0.3 and 0.2 when all strides fit. Changing the worker count can change the exact random windows. All profiles used the original compressed videos and action arrays.

Each profile ran 49 steps. Timing includes data loading and optimization for steps 9–48 (320 windows). The first eight steps and the checkpoint write on step 49 are excluded. The timing exclusion is independent of the optimizer's 100-step warmup.

| Data source | Workers per GPU | Prefetch per worker | Selective activation checkpointing | Mean s/step | P95 s/step | Windows/s |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Shared storage | 1 | 1 | On | 2.564 | 3.61 | 3.12 |
| Node cache | 4 | 2 | On | 2.301 | 3.42 | 3.48 |
| Node cache | 4 | 2 | Off | 1.406 | 2.06 | 5.69 |

The fastest profile kept intermediate activations for backward computation. Peak sampled memory use per GPU rose from about 69.5 GiB to 99.7 GiB. The cache and loader changes were tested together, so the first comparison cannot isolate their individual effects. These are short-run results on this hardware.

The launcher records timings in `benchmarks.jsonl` and the chosen profile in `selection.json`. It requires at least two successful trials. The production run reloads the original initialization and starts at step zero. It writes `train/node.log` and a full checkpoint every 1,000 steps under `train/pelican_sim/finetune/g2-mv/checkpoints/`. The node cache is temporary. The shared source manifest and initialization remain available after the job exits.

## Native RISE training

```
cd RISE/dynamics/dynamics_model 
# Navigate to the dynamics model directory before running the following commands
```

## Generated Samples


<p align="center">
   <img src="../rise_assets/conveyor.gif" alt="Conveyor demo" width="49%" />
   <img src="../rise_assets/backpack.gif" alt="Backpack demo" width="49%" />
</p>






## Data Format

The framework expects data in the LeRobot format. For optimal training performance, we strongly recommend pre-resizing images to **`[256, 192]` resolution** for each view. We use **three views (1 head view + 2 wrist views)** for both pretraining and task-specific finetuning.

### Directory Structure

All tasks should be organized in the `dataset` directory with the following structure:

```bash
# copy your dataset under the dataset directory
cp -r path/to/your/dataset dataset/
```

Each dataset is organized as follows:
```
task_A/
├── data/
│   └── chunk-000/
│       ├── episode_000000.parquet
│       ├── episode_000001.parquet
│       ├── episode_000002.parquet
│       └── ...
├── meta/
│   ├── info.json              
│   ├── episodes.jsonl        
│   ├── episodes_stats.jsonl   
│   └── tasks.jsonl        
└── videos/
    └── chunk-000/
        └── [video files]
```

### Video Preprocessing

The `preprocess.sh` script resizes all videos in the dataset to `256x192` resolution using ffmpeg, preserving aspect ratio with center padding. Processed videos are saved in `videos_small` while maintaining the original directory structure.

**Usage:**

```bash
# Process specific datasets
./preprocess.sh dataset1 [dataset2](optional)
```

The output would be as follows with **videos_small**:
```
task_A/
├── data/
├── meta/
└── videos/
└── videos_small/
│    └── chunk-000/
│        └── [video files]
```




## Model Checkpoints

### Base LTX Backbone

Download the LTX-Video backbone components (Text Encoder, Tokenizer, and VAE) using the provided script:

```bash
./download.sh
```

This script automatically downloads all required components from the [LTX-Video HuggingFace repository](https://huggingface.co/Lightricks/LTX-Video) to the `checkpoints` directory.

Alternatively, you can manually download the following components:
1. **Text Encoder**: [text_encoder](https://huggingface.co/Lightricks/LTX-Video/tree/main/text_encoder)
2. **Tokenizer**: [tokenizer](https://huggingface.co/Lightricks/LTX-Video/tree/main/tokenizer)
3. **VAE**: [vae](https://huggingface.co/Lightricks/LTX-Video/tree/main/vae)
4. **Pre-trained dynamics model**: [dynamics_model](https://huggingface.co/OpenDriveLab-org/RISE_Assets/tree/main/dynamics_model/pretrained), pretrained on Galaxea Open World and AgiBot World Alpha jointly.

Place all downloaded weights in the same directory and update the `pretrained_model_name_or_path` field in your configuration file.


## Training

### Pre-training

Pre-training is performed on large-scale robotic datasets to learn general dynamics priors. We utilize the following datasets:


- **Galaxea Open World Dataset**: [Galaxea-Open-World-Dataset](https://huggingface.co/datasets/OpenGalaxea/Galaxea-Open-World-Dataset/tree/main)
- **AgiBot World Alpha**: [AgiBotWorld-Alpha](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Alpha)


#### Steps

1. **Prepare Data**: Convert your datasets to the LeRobot format as described above.

2. **Configure Training**: Edit `configs/ltx_model/pretrain.yaml` according to the comments:
   - Set `pretrained_model_name_or_path` to your LTX backbone checkpoint directory
   - Set `diffusion_model.model_path` to your pre-trained diffusion checkpoint
   - Configure `data.train.data_roots` and `data.val.data_roots` to point to your dataset directories

3. **Launch Training**:
   ```bash
   bash train_task_centric.sh
   ```

### Fine-tuning

Fine-tuning adapts the pre-trained model to specific task domains using domain-specific datasets.

#### Steps

1. **Prepare Task-Specific Data**: Organize your fine-tuning dataset in the LeRobot format.

2. **Compute Action Normalization Statistics**: Use `norm.py` to compute and save normalization statistics:
   ```bash
   python norm.py --datasets <your_finetune_dataset> --save-config data/utils/action_norm.json
   ```
   This automatically computes min and max values for each dataset and saves them to a JSON configuration file.

3. **Configure Fine-tuning**: Edit `configs/ltx_model/finetune.yaml`:
   - Set `pretrained_model_name_or_path` to your LTX backbone checkpoint directory
   - Set `diffusion_model.model_path` to your diffusion checkpoint
   - Configure `data.train.data_roots` and `data.val.data_roots` for your fine-tuning dataset
   - Add `norm_config_path: data/utils/action_norm.json` to both `data.train` and `data.val` sections
   - The data loader will automatically use the normalization values from the config file based on dataset names

4. **Launch Fine-tuning**:
   ```bash
   bash task_finetune.sh
   ```


## Inference

The inference pipeline generates future video sequences conditioned on initial observations and action sequences.

### Steps

1. **Configure Inference**: Edit `configs/ltx_model/infer.yaml`:
   - Set `pretrained_model_name_or_path` your LTX backbone checkpoint directory
   - Set `diffusion_model.model_path` to your diffusion checkpoint

2. **Update Inference Script**: Edit `infer.sh` with appropriate paths

3. **Run Inference**:
   ```bash
   bash infer.sh
   ```

### Inference Parameters

- `--config_file`: Path to inference configuration file
- `--image_root`: Directory containing input observation images
- `--output_path`: Directory to save generated videos
- `--act_tokens_path`: Path to action token file (`.pt` format)
- `--norm_constant`: Normalization constant for action tokens (e.g., `FINETUNE_TASK`)
