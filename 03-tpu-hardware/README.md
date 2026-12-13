# 03 从公开资料看 TPU 硬件 / TPU hardware from public sources

```bash
python tpu_roofline.py
```

脚本做了四件事 / The script shows four things:

1. 用公开的每芯片指标（bf16 峰值算力、HBM 带宽）算出临界算术强度。/ Critical arithmetic intensity per chip, from public peak bf16 FLOPs and HBM bandwidth.
2. 用 `cost_analysis()` 算矩阵乘在不同 batch 下的算术强度，判断在每种芯片上是算力受限还是带宽受限。/ Matmul intensity at several batch sizes, and whether each chip would be compute-bound or bandwidth-bound.
3. 对第一篇的 loss 和一串逐元素运算做同样的判断。/ The same check for part 1's loss and an elementwise chain.
4. 估算 bf16 参数需要多少 HBM。/ How much HBM bf16 weights need.

芯片数据来自 [How to Scale Your Model](https://jax-ml.github.io/scaling-book/tpus) 第 2 部分，代码在 CPU 上就能跑。/ Chip numbers come from Part 2 of How to Scale Your Model. The script runs on a CPU.
