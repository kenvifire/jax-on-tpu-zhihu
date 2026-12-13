"""JAX on TPU 实战（三）：从公开资料看 TPU 硬件：MXU、HBM 和芯片互联

用公开的每芯片指标算出“临界算术强度”，再用 XLA 的 cost_analysis
判断一段代码在不同 TPU 上是算力受限还是带宽受限。
Runs on CPU, GPU or TPU. Run: python 03-tpu-hardware/tpu_roofline.py

芯片数据来自公开资料 / Chip numbers from public sources:
  "How to Scale Your Model", Part 2 (https://jax-ml.github.io/scaling-book/tpus)
"""
import jax
import jax.numpy as jnp

# 每芯片：bf16 峰值 FLOPs/s，HBM 带宽 bytes/s，HBM 容量 GiB
CHIPS = {
    "TPU v5e": (1.97e14, 8.2e11, 16),
    "TPU v5p": (4.59e14, 2.8e12, 96),
    "TPU v6e": (9.20e14, 1.6e12, 32),
    "TPU7x":   (2.31e15, 7.4e12, 192),
}


def section(title):
    print("\n" + "=" * 8 + " " + title + " " + "=" * 8)


def cost(f, *args):
    c = jax.jit(f).lower(*args).compile().cost_analysis()
    if isinstance(c, list):  # older JAX returns a list
        c = c[0]
    return c["flops"], c["bytes accessed"]


def verdict(intensity):
    out = []
    for name, (flops, bw, _) in CHIPS.items():
        out.append(f"{name}:{'算力' if intensity >= flops / bw else '带宽'}")
    return "  ".join(out)


def main():
    print("backend:", jax.default_backend())
    for d in jax.devices()[:4]:
        # 在 TPU 上会打印芯片型号和它在网格里的坐标 / on TPU: chip kind and mesh coords
        print(" ", d.device_kind, getattr(d, "coords", ""))

    section("1. 每块芯片的临界算术强度 / critical intensity per chip")
    print(f"{'chip':<9}{'bf16 TFLOPs/s':>15}{'HBM TB/s':>10}{'HBM GiB':>9}{'FLOPs/byte':>12}")
    for name, (flops, bw, gib) in CHIPS.items():
        print(f"{name:<9}{flops / 1e12:>15.0f}{bw / 1e12:>10.2f}{gib:>9}{flops / bw:>12.0f}")
    print("算术强度高于这个数，芯片算不过来（算力受限）；低于它，HBM 喂不过来（带宽受限）。")

    section("2. 矩阵乘 [B,4096] @ [4096,4096]，bf16")
    D = F = 4096
    w = jnp.zeros((D, F), jnp.bfloat16)
    print(f"{'B':>6}{'FLOPs/byte':>12}  结论 / bound by")
    for B in (1, 8, 64, 256, 1024, 4096):
        x = jnp.zeros((B, D), jnp.bfloat16)
        fl, by = cost(lambda a, b: a @ b, x, w)
        ai = fl / by
        print(f"{B:>6}{ai:>12.1f}  {verdict(ai)}")
    print("B 小的时候，算术强度约等于 B：一次只算几个 token，大部分时间在等权重从 HBM 读进来。")

    section("3. 第一篇的 loss 和一串逐元素运算")
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (256, 4))
    w4 = jnp.ones(4)
    y = jnp.zeros(256)

    def loss(w, x, y):
        return jnp.mean((x @ w - y) ** 2)

    def gelu_chain(x):
        z = x * 0.5
        z = z * (1.0 + jnp.tanh(0.79788456 * (x + 0.044715 * x ** 3)))
        return z * 2.0 + 1.0

    big = jax.random.normal(key, (4096, 4096))
    for name, f, args in (("loss", loss, (w4, x, y)), ("gelu_chain", gelu_chain, (big,))):
        fl, by = cost(f, *args)
        print(f"{name:<11} FLOPs={fl:>12.0f} bytes={by:>12.0f} FLOPs/byte={fl / by:6.2f}  {verdict(fl / by)}")
    print("逐元素运算的算术强度只有 1 左右，离临界值差两个数量级，在任何芯片上都是带宽受限。所以上一篇讲的融合这么重要。")

    section("4. 放得下吗：bf16 参数占多少 HBM / do the weights fit")
    for params_b in (8, 70):
        gib = params_b * 1e9 * 2 / 2**30
        fits = [n for n, (_, _, cap) in CHIPS.items() if cap >= gib]
        print(f"{params_b}B 参数 ≈ {gib:.0f} GiB；单芯片放得下参数：{', '.join(fits) or '都放不下，要切分到多块芯片'}")
    print("这里只算了参数。推理还要放 KV cache 和激活，训练还要放梯度和优化器状态，实际需要的内存大得多。")


if __name__ == "__main__":
    main()
