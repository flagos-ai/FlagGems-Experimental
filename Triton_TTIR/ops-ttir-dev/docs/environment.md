# 环境与源码来源

从本仓库根目录运行命令。离线核对报告用系统 Python 即可。测量时，每台机器使用对应平台的 Python 环境和一块空闲设备。构建工具链及模型规划服务独立于已冻结候选的回放。[复现入口](../README.md)

## NVIDIA H100

原实验使用 Linux x86_64、Python 3.12.3、H100 80GB HBM3（SM90）和 NVIDIA 驱动 580.126.20。隔离环境中 PyTorch 运行时为 `2.12.0+cu130`，PyPI 包版本为 `torch==2.12.0`。上游 Triton 为 3.7.0，NumPy 为 2.5.4。版本清单从原 Python venv 导出。针对 CPython 3.12 和 Linux x86_64，wheel 清单列出 PyPI 对应发行文件的地址和 SHA-256。42 个发行文件合计约 2.80 GB，全部版本及 wheel 标签已与原 venv 核对。已用经 PyPI 哈希核对的本地 wheel 缓存在空的 CPython 3.12 venv 中安装全部 42 项，`pip check` 通过，PyTorch、Triton、NumPy 版本及下列四个编译链文件的哈希与归档一致。

归档记录的 Triton wheel 内置 ptxas 为 12.8.93，与 PyTorch 的 CUDA 13.0 运行时分别固定。[wheel 安装清单](h100-cp312-linux-x86_64-wheels.txt) · [版本清单](h100-requirements.txt) · [原实验要求](../H100/TTIR_EXPERIMENT_REQUIREMENTS.md) · [设备快照](../H100/mm/tmp/results/runs/autotune_count_20261118T135029Z/environment.json) · [工具链指纹](../H100/attention_dkdv/tmp/results/toolchain.json) · [PyTorch 2.12.0 发行信息](https://pypi.org/project/torch/2.12.0/) · [Triton 3.7.0 发行信息](https://pypi.org/project/triton/3.7.0/)

```bash
# 在装有上述驱动和 Python 3.12.3 的 H100 节点，从仓库根目录执行
python3.12 -m venv .venv-h100
source .venv-h100/bin/activate
unset PYTHONPATH
python -m pip install --no-index --require-hashes -r docs/h100-cp312-linux-x86_64-wheels.txt
python -m pip check
nvidia-smi --query-gpu=index,name,driver_version,memory.used,utilization.gpu --format=csv
```

用下列检查确认实际导入的发行版和编译链。代码按当前 venv 的位置读取四个文件，与归档的 SHA-256 逐一比较。

```bash
python - <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import numpy
import torch
import triton

assert sys.version_info[:3] == (3, 12, 3)
assert (torch.__version__, triton.__version__, numpy.__version__) == (
    "2.12.0+cu130", "3.7.0", "2.5.4"
)
root = Path(triton.__file__).resolve().parent
assert root.is_relative_to(Path(sys.prefix).resolve())
record = json.loads(Path("H100/attention_dkdv/tmp/results/toolchain.json").read_text())
for archived_path, expected in record["files"].items():
    path = root / archived_path.split("/site-packages/triton/", 1)[1]
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    assert actual == expected, (path, actual, expected)
print("Triton compiler and ptxas match the archived build")
PY

# 用刚查到的空闲物理 GPU 编号替换 0
CUDA_VISIBLE_DEVICES=0 python reproduce.py --platform h100
```

Attention dK/dV 的历史协议锁定 SM 时钟为 1200 MHz。运行该算子需要在已分配的 H100 上具备调整和恢复 SM 时钟的权限。归档中使用 NVIDIA Compute Sanitizer 2025.2.0.0 的内存/竞争检查另有独立记录。[Attention 报告](../H100/attention_dkdv/report.md) · [工具版本](../H100/attention_dkdv/tmp/results/toolchain.json)

## 昇腾 910C

归档环境为 Python 3.12.13、PyTorch `2.10.0+cpu`、`torch_npu==2.10.0.post2`、FlagTree `0.7.0+ascend.git4f14b49a`，导出的 Triton API 版本为 `3.5.1`。目标为 `Ascend910_9382`。环境快照记录了 CANN 9.1.0 运行时和 mssanitizer，以及 CANN 9.0.1 的 `tools/bishengir/bin/bishengir-compile`。FlagTree 源码提交为 `4f14b49a9ad27554a017097065cf57504ab0a2e4`。归档提供版本及安装路径；原 FlagTree wheel、该 wheel 的校验和和完整 NPU Python 依赖清单仍需从相应环境提供方获得。[原机环境](../ascend/environment.json) · [910C 平台说明](../ascend/README.md) · [FlagTree 昇腾构建说明](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-ascend)

在已安装目标驱动、CANN 两个版本的 910C 节点上，先按厂商安装说明激活 CANN 9.1.0 运行时，然后将 9.0.1 的编译器目录放在 `PATH` 前面。示例使用归档的默认安装前缀。将环境变量 `FLAGTREE_WHEEL` 指向匹配所列提交、CPU 架构和 CPython 3.12 的 Ascend wheel。

```bash
python3.12 -m venv .venv-910c
source .venv-910c/bin/activate
export PATH="/usr/local/Ascend/cann-9.0.1/tools/bishengir/bin:$PATH"
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
python -m pip install 'torch_npu==2.10.0.post2' "${FLAGTREE_WHEEL:?Set FLAGTREE_WHEEL to the matching Ascend wheel}" numpy
python -m pip check
command -v bishengir-compile
command -v mssanitizer
npu-smi info
```

隔离空闲芯片，并确认 Python 后端识别出的目标。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0  # 替换为空闲物理芯片编号
python - <<'PY'
import sys
from importlib.metadata import version

import torch
import torch_npu
import triton
from triton.runtime import driver

assert sys.version_info[:3] == (3, 12, 13)
assert torch.__version__ == "2.10.0+cpu"
assert torch_npu.__version__ == "2.10.0.post2"
assert version("flagtree") == "0.7.0+ascend.git4f14b49a"
assert triton.__version__ == "3.5.1"
assert driver.active.get_current_target().arch == "Ascend910_9382"
PY
python reproduce.py --platform ascend
```

## Harness

独立搜索或提交 TTIR 候选的实验可从固定提交安装 Harness。两平台的报告表使用本仓库保留的多算子计时驱动。Harness 的独立示例对照 H100 LayerNorm 的两个行宽，其适配器、种子和计时口径见评价指南。[Harness 评价协议](https://github.com/zhangjieBaai/ttir-harness/blob/857b0b9f418a024074e0c9973fb8057944f74779/docs/evaluation.md)

```bash
git clone https://github.com/zhangjieBaai/ttir-harness.git ../ttir-harness
git -C ../ttir-harness checkout --detach 857b0b9f418a024074e0c9973fb8057944f74779
python -m pip install ../ttir-harness
ttir-harness --help
```

## 第三方源码与归属

| 内容 | 固定来源与归档 |
|---|---|
| Triton 教程代码，MIT | LayerNorm 前向与 dX 来自 v3.7.0 的 `05-layer-norm.py`，MM 来自 `03-matrix-multiplication.py`，Attention dK/dV 来自 `06-fused-attention.py`。Vector Add 来自提交 `22459e3dbcef2b403aab7ff2a3981309a3537e39`。Attention 教程保留 OpenAI kernel team 的署名与论文致谢。见 [LayerNorm](../H100/layer_norm/tmp/upstream/provenance.json)、[dX](../H100/layer_norm_backward_dx/tmp/upstream/provenance.json)、[MM](../H100/mm/tmp/upstream/provenance.json)、[Attention](../H100/attention_dkdv/tmp/upstream/provenance.json)、[Vector Add](../H100/vector_add/tmp/upstream/provenance.json) 与 [MIT 原文及版权声明](licenses/Triton-MIT.txt)。 |
| FlagGems 算子与辅助代码，Apache-2.0 | Mean、VarMean、Sum、LogSumExp、INT4 GEMM、grouped / biased MoE routing 和部分设备辅助函数从 FlagGems 实验提交 `ef8aea78fed8321c3e02a15bf31e847cd0579e4f` 提取。各算子 `tmp/upstream/` 保存原文；各算子报告和 provenance 记录提取边界、装饰器或启动适配。原文件包含 FlagOS Contributors 的版权声明。见 [实验 checkout](https://github.com/zhangjieBaai/FlagGems/tree/ef8aea78fed8321c3e02a15bf31e847cd0579e4f)、[Mean 来源](../H100/mean/tmp/upstream/provenance.json)、[INT4 快照](../H100/int4_gemm/tmp/upstream/source.py.snapshot)、[MoE 来源](../H100/moe_routing/tmp/upstream/provenance.json) 与 [Apache-2.0 原文](licenses/FlagGems-Apache-2.0.txt)。 |
| 研究基线和平台适配 | NormQuant 与 Partial Top-K 是实验编写的融合基线，各自保存上述 FlagGems 提交的参考源码。910C 平台另参考 FlagGems `d8dd76860470685354a13bef3b01695cb1e27883` 的分块与后端实现，并在归档中说明源级适配。见 [NormQuant 来源](../H100/norm_quant/tmp/upstream/provenance.json)、[Partial Top-K 来源](../H100/partial_topk/tmp/upstream/provenance.json)、[910C 契约](../ascend/contract.md)。 |

分发这些上游快照和提取代码时，应一并保留相应的许可原文、原文件的版权及署名、修改或提取说明。两份许可副本分别取自原实验 Triton 3.7.0 wheel 的 `dist-info/licenses/LICENSE` 和上述 FlagGems 提交的根 `LICENSE`。两仓库的原创脚本、报告及图表由权利人另行确定发布许可。
