"""JAX on TPU 实战（四）：用 jax.sharding 和 shard_map 把模型切到多块芯片上

没有 TPU 也能跑：在 CPU 上模拟 8 个设备。在 TPU VM 上运行时用的是真实芯片。
Runs on a laptop: 8 CPU devices are simulated. On a TPU VM it uses the real chips.
Run: python 04-sharding/sharding.py
"""
import re

import jax

# 必须在第一次用到设备之前设置；只影响 CPU 后端 / must run before devices are used; CPU only
jax.config.update("jax_num_cpu_devices", 8)

import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P


def make_mesh(shape, names):
    # 新版 JAX 的 make_mesh 默认是 Explicit 模式（切分写进类型）；这里用 Auto，让 XLA 自己决定
    # Newer JAX defaults to Explicit axes (sharding in types); Auto lets XLA decide
    return jax.make_mesh(shape, names, axis_types=(AxisType.Auto,) * len(names))


def section(title):
    print("\n" + "=" * 8 + " " + title + " " + "=" * 8)


def show(name, arr):
    """打印每个设备上放的是哪一块 / which block of the array each device holds"""
    print(f"{name}: shape={arr.shape}  spec={arr.sharding.spec}")
    for s in sorted(arr.addressable_shards, key=lambda s: s.device.id)[:4]:
        idx = ", ".join(f"{sl.start or 0}:{sl.stop if sl.stop is not None else n}"
                        for sl, n in zip(s.index, arr.shape))
        print(f"   device {s.device.id}: [{idx}]  local shape {s.data.shape}")
    print("   ...")


def collectives(compiled):
    """数一数编译后的 HLO 里有哪些通信、各搬多少字节 / collectives in the compiled HLO and their sizes"""
    sizes = {"f32": 4, "bf16": 2, "f16": 2, "s32": 4}
    ops = ["all-reduce", "all-gather", "reduce-scatter", "all-to-all", "collective-permute"]
    found = {}
    for line in compiled.as_text().splitlines():
        for op in ops:
            m = re.search(rf"= (.*?) {op}(-start)?\(", line)
            if m:
                nbytes = sum(sizes.get(t, 4) * eval("*".join(d.split(",")) or "1")
                             for t, d in re.findall(r"(\w+)\[([\d,]*)\]", m.group(1)))
                n, b = found.get(op, (0, 0))
                found[op] = (n + 1, b + nbytes)
    if not found:
        return "无通信 / none"
    return ", ".join(f"{op} x{n} ({b / 1024:.0f} KiB)" for op, (n, b) in found.items())


def main():
    print("backend:", jax.default_backend(), " devices:", len(jax.devices()))
    if len(jax.devices()) != 8:
        raise SystemExit("这个脚本按 8 个设备写的，比如 CPU 模拟或 v5e-8 / v6e-8 / this script expects 8 devices")

    section("1. 设备网格 / Mesh")
    # 8 个设备排成 4x2，两个轴分别叫 data 和 model
    mesh = make_mesh((4, 2), ("data", "model"))
    print(dict(mesh.shape))

    section("2. 用 PartitionSpec 描述怎么切 / NamedSharding + PartitionSpec")
    B, D, F = 16, 512, 2048
    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    x = jax.device_put(jax.random.normal(k1, (B, D)), NamedSharding(mesh, P("data", None)))
    w1 = jax.device_put(jax.random.normal(k2, (D, F)) * 0.02, NamedSharding(mesh, P(None, "model")))
    w2 = jax.device_put(jax.random.normal(k3, (F, D)) * 0.02, NamedSharding(mesh, P("model", None)))
    show("x  按行切到 data 轴", x)
    show("w1 按列切到 model 轴", w1)

    section("3. 自动切分：jit 看到切好的输入，自己插通信 / jit inserts the collectives")

    def mlp(x, w1, w2):
        return jax.nn.relu(x @ w1) @ w2

    out = jax.jit(mlp)(x, w1, w2)
    show("out", out)
    print("编译后的通信 / collectives:", collectives(jax.jit(mlp).lower(x, w1, w2).compile()))
    ref = mlp(jax.device_get(x), jax.device_get(w1), jax.device_get(w2))
    print("和不切分的结果一致 / matches unsharded:", bool(jnp.allclose(out, ref, atol=1e-4)))

    section("4. 手动切分：shard_map 写每个设备上的代码 / per-device code")

    @jax.jit
    @jax.shard_map(mesh=mesh,
                   in_specs=(P("data", None), P(None, "model"), P("model", None)),
                   out_specs=P("data", None))
    def mlp_manual(x, w1, w2):
        # 这里看到的是本设备的那一块 / local blocks: x[4,512], w1[512,1024], w2[1024,512]
        h = jax.nn.relu(x @ w1)         # 每个设备算一半的隐藏单元，不需要通信
        y = h @ w2                      # 得到的是部分和 / a partial sum
        return jax.lax.psum(y, "model")  # 在 model 轴上加起来 / sum over the model axis

    out2 = mlp_manual(x, w1, w2)
    print("本设备看到的块 / local shapes: x", (B // 4, D), " w1", (D, F // 2), " w2", (F // 2, D))
    print("编译后的通信 / collectives:", collectives(mlp_manual.lower(x, w1, w2).compile()))
    print("和自动切分结果一致 / matches jit version:", bool(jnp.allclose(out, out2, atol=1e-4)))

    section("5. 数据并行 vs 模型并行：训练一步的通信 / one training step")

    def loss(params, x):
        w1, w2 = params
        return jnp.mean((mlp(x, w1, w2) - x) ** 2)

    @jax.jit
    def step(params, x):
        g = jax.grad(loss)(params, x)
        return jax.tree.map(lambda p, g: p - 0.1 * g, params, g)

    data_mesh = make_mesh((8,), ("data",))
    model_mesh = make_mesh((8,), ("model",))
    w1_, w2_ = jax.device_get(w1), jax.device_get(w2)
    x_ = jax.device_get(x)
    setups = {
        # 数据并行：参数每个设备一份，batch 切 8 份
        "数据并行 / data parallel": (
            NamedSharding(data_mesh, P()), NamedSharding(data_mesh, P()),
            NamedSharding(data_mesh, P("data", None))),
        # 模型并行：参数切 8 份，batch 每个设备一份
        "模型并行 / model parallel": (
            NamedSharding(model_mesh, P(None, "model")), NamedSharding(model_mesh, P("model", None)),
            NamedSharding(model_mesh, P())),
    }
    for name, (s1, s2, sx) in setups.items():
        params = (jax.device_put(w1_, s1), jax.device_put(w2_, s2))
        xs = jax.device_put(x_, sx)
        c = step.lower(params, xs).compile()
        mem = c.memory_analysis()
        arg_kib = getattr(mem, "argument_size_in_bytes", 0) / 1024
        print(f"{name}: 通信 {collectives(c)}；每个设备的输入约 {arg_kib:.0f} KiB / per-device inputs")
    print("数据并行：每个设备放一整份参数，反向算完后把整份梯度加起来。")
    print("模型并行：每个设备只放 1/8 的参数，要加起来的是激活，比梯度小得多；但 batch 一大，激活也会变大。")


if __name__ == "__main__":
    main()
