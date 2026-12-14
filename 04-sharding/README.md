# 04 用 jax.sharding 和 shard_map 切分模型 / Sharding a model with jax.sharding and shard_map

```bash
python sharding.py
```

没有 TPU 也能跑：脚本用 `jax.config.update("jax_num_cpu_devices", 8)` 在 CPU 上模拟 8 个设备。需要较新的 JAX（有 `jax.shard_map` 和 `jax.make_mesh`）。/ No TPU needed: the script simulates 8 CPU devices. Needs a recent JAX with `jax.shard_map` and `jax.make_mesh`.

脚本做了五件事 / The script shows five things:

1. 用 `jax.make_mesh` 把 8 个设备排成 4x2 的网格。/ Arrange 8 devices as a 4x2 mesh.
2. 用 `NamedSharding` 和 `PartitionSpec` 切输入和权重，打印每个设备拿到哪一块。/ Shard inputs and weights, and print which block each device holds.
3. 自动切分：`jax.jit` 根据输入的切分自己插入通信，数一数编译后的 HLO 里有几个 all-reduce。/ Automatic: jit inserts the collectives; count them in the compiled HLO.
4. 手动切分：用 `jax.shard_map` 写每个设备上的代码，自己调用 `psum`。/ Manual: per-device code with `jax.shard_map` and an explicit `psum`.
5. 对比数据并行和模型并行训练一步要通信多少数据。/ Compare how much data one training step moves under data and model parallelism.

在 8 芯片的 TPU VM（比如 v5e-8、v6e-8）上运行时，用的是真实芯片，`make_mesh` 会按芯片拓扑排列设备。/ On an 8-chip TPU VM (such as v5e-8 or v6e-8) it uses the real chips, and `make_mesh` orders devices by the chip topology.
