#!/usr/bin/env bash
# JAX on TPU 实战（五）：在 Cloud TPU VM 上用 MaxText 训练一个小语言模型。
# Train a small language model with MaxText on a Cloud TPU VM.
#
# 这不是一键脚本，请分段复制执行。命令来自 Cloud TPU 和 MaxText 的公开文档。
# Not a one-shot script: copy it section by section. Commands follow the public
# Cloud TPU and MaxText docs. TPU VMs are billed while they exist, so delete the
# VM at the end.

# ---- 1. 在自己电脑上：建 bucket 和 TPU VM / on your machine ----
export PROJECT_ID=your-project
export ZONE=your-zone            # 选一个有 v5e 的区域 / a zone that offers v5e
export TPU_NAME=maxtext-demo
export BUCKET=gs://your-bucket   # 放日志和 checkpoint / logs and checkpoints

gcloud storage buckets create $BUCKET --project=$PROJECT_ID
gcloud compute tpus tpu-vm create $TPU_NAME \
  --project=$PROJECT_ID --zone=$ZONE \
  --accelerator-type=v5litepod-8 \
  --version=v2-alpha-tpuv5-lite
gcloud compute tpus tpu-vm ssh $TPU_NAME --project=$PROJECT_ID --zone=$ZONE

# ---- 2. 在 TPU VM 上：安装 MaxText / on the TPU VM ----
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
uv venv --python 3.12 --seed maxtext_venv && source maxtext_venv/bin/activate
uv pip install "maxtext[tpu]==0.2.7" --resolution=lowest
install_tpu_pre_train_extra_deps
python3 -c "import jax; print(jax.devices())"   # 应该看到 8 个 TPU 设备 / expect 8 TPU devices

export BASE_OUTPUT_DIRECTORY=gs://your-bucket/maxtext-output

# ---- 3. 合成数据跑 10 步，默认约 1B 参数 / 10 steps on synthetic data, default ~1B model ----
python3 -m maxtext.trainers.pre_train.train \
  run_name=smoke base_output_directory=$BASE_OUTPUT_DIRECTORY \
  dataset_type=synthetic steps=10

# ---- 4. 约 1.6 亿参数的小模型，流式读 C4 / a ~163M model streaming C4 from Hugging Face ----
python3 -m maxtext.trainers.pre_train.train \
  run_name=small-c4 base_output_directory=$BASE_OUTPUT_DIRECTORY \
  dataset_type=hf hf_path=allenai/c4 hf_data_dir=en \
  tokenizer_path=google-t5/t5-large vocab_size=32128 \
  base_emb_dim=768 base_num_query_heads=12 base_num_kv_heads=12 \
  base_mlp_dim=3072 base_num_decoder_layers=12 head_dim=64 \
  max_target_length=1024 per_device_batch_size=8 \
  learning_rate=3e-4 steps=2000

# 换一种切法：4 路 FSDP x 2 路张量并行 / another layout: fsdp 4 x tensor 2
#   在上面的命令后加 / append:  ici_fsdp_parallelism=4 ici_tensor_parallelism=2

# ---- 5. 用完删掉 TPU VM / delete the TPU VM when done (on your machine) ----
gcloud compute tpus tpu-vm delete $TPU_NAME --project=$PROJECT_ID --zone=$ZONE
