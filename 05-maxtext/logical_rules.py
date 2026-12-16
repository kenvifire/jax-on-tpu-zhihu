"""JAX on TPU 实战（五）：MaxText 怎么把逻辑轴名映射到网格轴上。

Shows how MaxText turns the logical axis names on each weight (embed, mlp,
heads, vocab ...) into a PartitionSpec on the device mesh, using MaxText's own
rules from configs/base.yml and its own resolver. Runs on CPU with 8 simulated
devices; on an 8-chip TPU VM it uses the real chips.

    python logical_rules.py                    # fsdp=8
    python logical_rules.py --fsdp 4 --tensor 2
"""

import argparse
import os

import jax

jax.config.update("jax_num_cpu_devices", 8)  # ignored on TPU

import yaml
from importlib import resources
from jax.sharding import AxisType, NamedSharding
from maxtext.utils import sharding as mt_sharding

# Logical axes of a few llama2-style weights, as written in MaxText's layers
# (linears.py, attentions.py, embeddings.py). Shapes follow this part's tiny model.
EMB, MLP, HEADS, HEAD_DIM, VOCAB = 256, 1024, 4, 64, 1024
WEIGHTS = {
    "token embedding": (("vocab", "embed_vocab"), (VOCAB, EMB)),
    "attention query": (("embed_attn", "q_heads", "kv"), (EMB, HEADS, HEAD_DIM)),
    "attention out": (("heads", "kv", "embed_attn"), (HEADS, HEAD_DIM, EMB)),
    "MLP wi (up)": (("embed", "mlp"), (EMB, MLP)),
    "MLP wo (down)": (("mlp", "embed"), (MLP, EMB)),
}


def load_base_config():
    path = resources.files("maxtext") / "configs" / "base.yml"
    with path.open() as f:
        cfg = yaml.safe_load(f)
    return cfg["mesh_axes"], [tuple(r) for r in cfg["logical_axis_rules"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fsdp", type=int, default=-1)
    ap.add_argument("--tensor", type=int, default=1)
    ap.add_argument("--data", type=int, default=1)
    args = ap.parse_args()

    n = jax.device_count()
    sizes = {"data": args.data, "fsdp": args.fsdp, "tensor": args.tensor}
    if sizes["fsdp"] == -1:  # like ici_fsdp_parallelism: -1, take what is left
        sizes["fsdp"] = n // (sizes["data"] * sizes["tensor"])

    mesh_axes, rules = load_base_config()
    shape = tuple(sizes.get(a, 1) for a in mesh_axes)
    mesh = jax.make_mesh(shape, tuple(mesh_axes),
                         axis_types=(AxisType.Auto,) * len(mesh_axes))
    print(f"{n} devices, mesh: " +
          ", ".join(f"{a}={s}" for a, s in zip(mesh_axes, shape) if s > 1))
    print()

    for name, (logical, shp) in WEIGHTS.items():
        spec = mt_sharding.logical_to_mesh_axes(logical, mesh, rules=rules)
        x = jax.device_put(jax.numpy.zeros(shp, jax.numpy.float32),
                           NamedSharding(mesh, spec))
        local = x.addressable_shards[0].data.shape
        print(f"{name:16s} logical={logical}")
        print(f"{'':16s} spec={spec}  global={shp} per-device={local}")


if __name__ == "__main__":
    main()
