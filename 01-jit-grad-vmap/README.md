# 01 为什么是 JAX：jit、grad、vmap / Why JAX: jit, grad and vmap

```bash
python jit_grad_vmap.py
```

脚本做了四件事 / The script shows four things:

1. 用 `jax.jit(jax.grad(loss))` 梯度下降拟合一个线性模型，结果接近 `[1, -2, 3, 0.5]`。/ Fits a linear model with gradient descent; the weights end up close to `[1, -2, 3, 0.5]`.
2. 用 `jax.vmap` 算每个样本单独的梯度，形状 `(128, 4)`。/ Per-example gradients with `jax.vmap`, shape `(128, 4)`.
3. 用 `jax.make_jaxpr` 看 JAX 记录下的运算。/ Prints the traced operations with `jax.make_jaxpr`.
4. 演示 jit 只在第一次调用和形状变化时重新追踪。/ Shows that jit traces only on the first call and when the input shape changes.
