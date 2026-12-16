# JAX on TPU 实战 / JAX on TPU in Practice

知乎专栏「JAX on TPU 实战」的配套代码。从最小的例子开始，一步步写到在 TPU 上训练和部署一个小模型。每篇文章一个目录，代码都能直接运行。

Companion code for my Zhihu series on JAX and TPU. It starts from the smallest examples and builds up to training and serving a small model on TPU. One folder per article, and every script runs as is.

> 本系列只用公开文档、论文和开源代码，观点仅代表个人，与雇主无关。
> This series uses only public docs, papers and open-source code. Views are my own and not my employer's.

## 目录 / Contents

| # | 主题 / Topic | 代码 / Code |
| --- | --- | --- |
| 01 | 为什么是 JAX：jit、grad、vmap / Why JAX: jit, grad and vmap | [01-jit-grad-vmap](01-jit-grad-vmap) |
| 02 | XLA 到底对你的代码做了什么 / What XLA does to your code | [02-xla-compiled](02-xla-compiled) |
| 03 | 从公开资料看 TPU 硬件 / TPU hardware from public sources | [03-tpu-hardware](03-tpu-hardware) |
| 04 | 用 jax.sharding 和 shard_map 切分模型 / Sharding a model with jax.sharding and shard_map | [04-sharding](04-sharding) |
| 05 | 用 MaxText 在 Cloud TPU VM 上训练小模型 / Training a small LLM with MaxText on a Cloud TPU VM | [05-maxtext](05-maxtext) |

后续文章会陆续加入。/ More parts will be added as the series goes on.

## 运行 / Running

```bash
pip install -r requirements.txt   # CPU
# 在 TPU VM 上 / on a TPU VM:
pip install -U "jax[tpu]"
python 01-jit-grad-vmap/jit_grad_vmap.py
python 02-xla-compiled/xla_inside.py
python 03-tpu-hardware/tpu_roofline.py
python 04-sharding/sharding.py
```

第五篇用 MaxText，安装和运行方法见 [05-maxtext](05-maxtext)。/ Part 5 uses MaxText; see [05-maxtext](05-maxtext) for setup.

前四篇的代码在普通笔记本的 CPU 上就能跑通，第四篇在 CPU 上模拟 8 个设备。/ Parts 1 to 4 run fine on a laptop CPU; part 4 simulates 8 devices.
