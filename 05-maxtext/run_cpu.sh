#!/usr/bin/env bash
# JAX on TPU 实战（五）：在 CPU 上用 8 个模拟设备跑通 MaxText 训练。
# Run MaxText training on CPU with 8 simulated devices, no TPU needed.
#
# 先装好 MaxText / install first (Linux, Python 3.12):
#   uv venv --python 3.12 --seed .venv && source .venv/bin/activate
#   uv pip install "maxtext[tpu]==0.2.7" --resolution=lowest
set -euo pipefail

export JAX_PLATFORMS=cpu
export XLA_FLAGS=--xla_force_host_platform_device_count=8
OUT=${OUT:-$PWD/maxtext-out}

# 一个很小的 Llama2 风格模型 / a tiny llama2-style model
TINY="per_device_batch_size=1 max_target_length=256 \
  base_emb_dim=256 base_num_query_heads=4 base_num_kv_heads=4 \
  base_mlp_dim=1024 base_num_decoder_layers=4 head_dim=64 \
  enable_checkpointing=false learning_rate=1e-3"
CPU="hardware=cpu skip_jax_distributed_system=true base_output_directory=$OUT"

echo "== 1. synthetic data, fsdp=8 =="
python3 -m maxtext.trainers.pre_train.train $CPU $TINY \
  run_name=synthetic dataset_type=synthetic vocab_size=1024 steps=20

echo "== 2. synthetic data, fsdp=4 x tensor=2 =="
python3 -m maxtext.trainers.pre_train.train $CPU $TINY \
  run_name=fsdp4_tp2 dataset_type=synthetic vocab_size=1024 steps=5 \
  ici_fsdp_parallelism=4 ici_tensor_parallelism=2

echo "== 3. real text: MaxText's small C4 test file + the Qwen3 tokenizer it ships =="
# 测试用的 C4 小文件在 MaxText 仓库里 / the small C4 test file lives in the MaxText repo
[ -d maxtext-src ] || git clone --depth 1 https://github.com/AI-Hypercomputer/maxtext.git maxtext-src
DATA=maxtext-src/tests/assets/local_datasets/c4_en_dataset_minimal/hf/c4
TOK=$(python3 -c "import maxtext, os; print(os.path.join(os.path.dirname(maxtext.__file__), 'assets/tokenizers/qwen3-tokenizer'))")
HF_HUB_OFFLINE=1 python3 -m maxtext.trainers.pre_train.train $CPU $TINY \
  run_name=c4_tiny dataset_type=hf hf_path=parquet \
  "hf_train_files=$DATA/c4-train-*.parquet" \
  tokenizer_path="$TOK" vocab_size=151936 steps=60
# 这个文件很小，大约 20 步就读完了，MaxText 会打印 "You may have run out of training data" 后正常退出。
# The file is small: data runs out after about 20 steps and MaxText exits normally.
