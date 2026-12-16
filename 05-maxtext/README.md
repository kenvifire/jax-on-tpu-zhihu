# 05 用 MaxText 在 Cloud TPU VM 上训练一个小语言模型 / Training a small LLM with MaxText on a Cloud TPU VM

[MaxText](https://github.com/AI-Hypercomputer/maxtext) 是 Google 开源的纯 JAX 大模型训练框架（Apache 2.0）。本目录的代码用 MaxText 0.2.7 测过。/ MaxText is Google's open-source, pure-JAX LLM training library (Apache 2.0). Tested with MaxText 0.2.7.

| 文件 / File | 做什么 / What it does | 需要 TPU？/ TPU? |
| --- | --- | --- |
| `run_cpu.sh` | 在 CPU 上模拟 8 个设备，跑三次小训练：合成数据、换一种切法、真实文本 / three tiny runs on 8 simulated CPU devices: synthetic data, another sharding layout, real text | 不需要 / no |
| `logical_rules.py` | 用 MaxText 自己的规则，打印每个权重怎么切到网格上 / prints how each weight is sharded, using MaxText's own rules | 不需要 / no |
| `run_tpu_vm.sh` | 建 v5e-8 TPU VM、安装、训练约 1.6 亿参数的模型、删除 VM / create a v5e-8 TPU VM, install, train a ~163M model, delete the VM | 需要 / yes |

```bash
uv venv --python 3.12 --seed .venv && source .venv/bin/activate
uv pip install "maxtext[tpu]==0.2.7" --resolution=lowest
bash run_cpu.sh
python logical_rules.py
python logical_rules.py --fsdp 4 --tensor 2
```

MaxText 只在 Linux 上测试。CPU 上跑，内存峰值约 6.5 GB，全部跑完大约两分钟。/ MaxText is tested on Linux only. The CPU runs peak at about 6.5 GB of RAM and take about two minutes.

`run_tpu_vm.sh` 会创建按时计费的 TPU VM，用完记得删除。/ `run_tpu_vm.sh` creates a TPU VM that is billed while it exists; delete it when you are done.
