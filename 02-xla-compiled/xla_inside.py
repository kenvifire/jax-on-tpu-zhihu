"""JAX on TPU 实战（二）：XLA 到底对你的代码做了什么

把第一篇的 loss 函数从 jaxpr 一路看到编译后的 HLO，看清算子融合。
Runs on CPU, GPU or TPU. Run: python 02-xla-compiled/xla_inside.py
"""
import time

import jax
import jax.numpy as jnp


def loss(w, x, y):
    pred = x @ w
    return jnp.mean((pred - y) ** 2)


def gelu_chain(x):
    # 一串逐元素运算：不融合的话，每一步都要把整个数组读一遍、写一遍
    y = x * 0.5
    y = y * (1.0 + jnp.tanh(0.79788456 * (x + 0.044715 * x ** 3)))
    return y * 2.0 + 1.0


def section(title):
    print("\n" + "=" * 8 + " " + title + " " + "=" * 8)


def entry(hlo_text):
    # 只看 ENTRY 这一段：真正按顺序执行的就是这几步
    return hlo_text[hlo_text.find("ENTRY"):]


def count_fusions(hlo_text):
    return sum(1 for line in entry(hlo_text).splitlines() if " fusion(" in line)


def bench(f, *args, n=20):
    jax.block_until_ready(f(*args))  # warm up / compile
    t0 = time.perf_counter()
    for _ in range(n):
        out = f(*args)
    jax.block_until_ready(out)
    return (time.perf_counter() - t0) / n * 1e3


def main():
    print("backend:", jax.default_backend(), jax.devices())
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (256, 4))
    w = jnp.ones(4)
    y = jnp.zeros(256)

    section("1. jaxpr: JAX traced what")
    print(jax.make_jaxpr(loss)(w, x, y))

    lowered = jax.jit(loss).lower(w, x, y)
    section("2. StableHLO: what JAX hands to XLA")
    print(lowered.as_text())

    compiled = lowered.compile()
    hlo = compiled.as_text()
    section("3. Optimized HLO: what XLA turned it into")
    print(entry(hlo))
    print("fusion kernels:", count_fusions(hlo))

    cost = compiled.cost_analysis()
    if isinstance(cost, list):  # older JAX returns a list
        cost = cost[0]
    if cost:
        section("4. XLA cost estimate")
        for k in ("flops", "bytes accessed"):
            if k in cost:
                print(f"{k}: {cost[k]:.0f}")

    section("5. Fusion pays off: op-by-op vs jit")
    big = jax.random.normal(key, (4096, 4096))
    eager_ms = bench(gelu_chain, big)
    jit_ms = bench(jax.jit(gelu_chain), big)
    print(f"op-by-op: {eager_ms:.1f} ms   jit (fused): {jit_ms:.1f} ms   speedup: {eager_ms / jit_ms:.1f}x")
    n_ops = len(jax.make_jaxpr(gelu_chain)(big).jaxpr.eqns)
    gelu_hlo = jax.jit(gelu_chain).lower(big).compile().as_text()
    print(f"gelu_chain: {n_ops} ops in jaxpr -> {count_fusions(gelu_hlo)} fusion kernel(s) after XLA")


if __name__ == "__main__":
    main()
