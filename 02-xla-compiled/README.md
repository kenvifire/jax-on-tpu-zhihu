# 02 XLA 到底对你的代码做了什么 / What XLA does to your code

```bash
python xla_inside.py
```

脚本做了五件事 / The script shows five things:

1. 用 `jax.make_jaxpr` 看第一篇 loss 函数的 jaxpr。/ The jaxpr of part 1's loss function.
2. 用 `.lower().as_text()` 看交给 XLA 的 StableHLO。/ The StableHLO that JAX hands to XLA.
3. 用 `.compile().as_text()` 看优化后的 HLO，数一数有几个 fusion。/ The optimized HLO, with a count of fusion kernels.
4. 用 `cost_analysis()` 看 XLA 估算的计算量和访存量。/ XLA's estimate of flops and bytes accessed.
5. 对比一串逐元素运算不加 jit 和加 jit 的耗时：10 个运算融合成 1 个 kernel。/ Times an elementwise chain op-by-op and under jit: 10 ops fuse into 1 kernel.

在 CPU 上测得 jit 约快 10 倍，具体数字因机器而异；在 TPU 上运行可以对比两边的 HLO。/ On a CPU the jit version was about 10x faster; numbers vary by machine. Run it on a TPU to compare the HLO.
