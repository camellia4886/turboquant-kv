# CUDA 融合重建 4 位 V Cache

在 RTX 5060 Laptop GPU 上运行 Qwen3-0.6B 全部 28 层。4,096 token 前缀下，融合版相对原量化版的解码吞吐提高 **12.0%**，p50 延迟从 **51.81 降到 46.40 ms/token**，两版常驻 KV 都是 **284.7 MiB**。同组原生 FP16 为 22.52 tokens/s 和 449.8 MiB，融合版少用 **36.7%** 的常驻 KV，吞吐比原生 FP16 低 **6.4%**。

![RTX 5060 上三路解码吞吐和历史 V 重建耗时](results/cuda-fused/comparison.png)

## 实现

原量化路径以 PyTorch 算子依次解包历史 V 的 4 位码字、查码表、乘逐行范数、转成 FP16，再与本步旋转后的 FP16 V 拼接。融合版在一个 CUDA kernel 中完成这一串操作。每个线程读取一个打包字节，解出两个值并写入相邻的 FP16 元素，当前步的 V 直接拷到同一个输出。CuPy 负责 NVRTC 编译和启动 kernel，传入的是 PyTorch 张量的设备指针，kernel 运行在当前 PyTorch CUDA stream 上。 [CUDA 实现](fused_values.py) · [CuPy RawModule](https://docs.cupy.dev/en/latest/reference/generated/cupy.RawModule.html) · [CuPy Stream](https://docs.cupy.dev/en/stable/reference/generated/cupy.cuda.Stream.html)

两种量化版都用 FP16 存 K、4 位 TurboQuant-MSE 码字和 FP32 范数存 V。解码时重建出的 V 交给相同的 PyTorch SDPA，注意力的加权和再旋回原空间。融合版仍会为 SDPA 生成临时 FP16 V。4,096 token 时的解码阶段峰值已分配显存约为 1,566 MiB，两种量化版相近。 [缓存接入](cuda_cache.py) · [分段汇总](results/cuda-fused/profile_summary.csv)

## 实测

Windows、RTX 5060 Laptop GPU（约 8 GiB）、PyTorch 2.8.0+cu128、CuPy 14.2.0、FP16 权重。Qwen3-0.6B 在单请求下逐 token 解码。WikiText-2 raw 测试集每个前缀长度取相同的 6 个位置，每个模式在每个位置评测连续 16 个 token。每个窗口轮换模式顺序。吞吐按逐 token 前向平均耗时计算，常驻 KV 包括预分配缓存以及共享的旋转矩阵和码表。 [模型和数据版本、窗口位置](results/cuda-fused/manifest.json)

| 前缀长度 | 原生 FP16（tokens/s） | 原量化版（tokens/s） | 融合量化版（tokens/s） | 常驻 KV（原生 / 量化，MiB） |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 34.04 | 25.30 | 25.83 | 57.8 / 36.6 |
| 2,048 | 33.83 | 26.01 | 25.93 | 225.8 / 143.0 |
| 4,096 | 22.52 | 18.82 | **21.08** | 449.8 / **284.7** |

**分段耗时。** 单独运行 CUDA event 插桩，每种量化版在每个长度测 8 个解码步，逐步加总 28 层，再对步骤取中位数。历史 V 重建和拼接在 2,048 token 时从 **4.10 降到 2.25 ms/步**，在 4,096 token 时从 **6.09 降到 2.21 ms/步**（减少 **63.8%**）。整模吞吐以无插桩的三路对照为准。512 和 2,048 token 的实测吞吐变化很小。 [汇总](results/cuda-fused/profile_summary.csv) · [分步记录](results/cuda-fused/profile_steps.csv)

**数值对照。** 融合版与原量化版的 288 个对应评测位置的 top-1 预测和 NLL 全部一致。4,096 token 时，两种量化版对原生 FP16 的 top-1 一致率为 95/96，困惑度为 15.409，原生 FP16 为 15.364。回归测试覆盖多个 batch 和 KV head、非默认 CUDA stream，以及小型 Qwen3 的预填充和连续解码。 [解码汇总](results/cuda-fused/summary.csv) · [逐 token 记录](results/cuda-fused/decode_steps.csv) · [各窗口记录](results/cuda-fused/windows.csv) · [回归测试](test_inference_cache.py)

## 复跑

在项目根目录打开 PowerShell，用 Python 3.12 创建独立环境。Windows 下用随 CUDA runtime wheel 安装的头文件，并使用 PyTorch 环境中的 CUDA 12.8 NVRTC。第一次融合解码会触发编译，脚本在正式计时前预热。 [PyTorch CUDA wheel](https://pytorch.org/get-started/previous-versions/) · [CuPy 安装文档](https://docs.cupy.dev/en/stable/install.html)

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r requirements-fused.txt
$env:CUDA_PATH = (Resolve-Path .\.venv\Lib\site-packages\nvidia\cuda_runtime).Path
& $python -m unittest discover -v

& $python cuda_benchmark.py --modes fp16 fp16_k_tq4_v fp16_k_tq4_v_fused --windows 6 --steps 16 --demo-tokens 32 --out results/reproduced
& $python profile_cuda.py --modes fp16_k_tq4_v fp16_k_tq4_v_fused --out results/reproduced
& $python plot_fused.py --results results/reproduced
```

两个评测脚本默认下载固定版本的模型和 WikiText-2。已有权重目录和测试集 Parquet 文件时，可分别传 `--model-dir` 和 `--dataset-file`。只验证 CUDA 路径时，可给整模评测加 `--contexts 512 --windows 1 --steps 3 --demo-tokens 8`，并指定单独的输出目录。
