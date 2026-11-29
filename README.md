# TurboQuant 低比特 KV Cache 复现与误差评测

项目把 TurboQuant-MSE 接入 **Qwen3-0.6B 全部 28 层的实际 CPU 推理**。压缩后的 KV Cache 跨解码步骤保留，模型基于它生成文本。另有单层实验，用于分析随机旋转、球面码本和 K/V 分别量化对注意力的影响。 [TurboQuant 论文](https://arxiv.org/html/2504.19874v1#S3.SS1)

**CUDA 融合优化。** 在 RTX 5060 Laptop GPU 上，4,096 token 时把 4 位 V 的解包、反量化和拼接融合到一个 CUDA kernel，常驻 KV 维持 284.7 MiB，解码从 18.82 提升到 21.08 tokens/s。 [实测报告与复跑命令](cuda-fused.md)

## 整模推理

`inference_cache.py` 使用 Transformers 的 `CacheLayerMixin` 和注册式注意力接口。预填充写入缓存，每个解码步只新增当前 token 的码字和尺度。历史 K/V 的常驻存储使用打包字节，注意力计算时临时解包。缓存以给定的最大 token 数预分配，一次跑一个序列。 [Transformers 缓存接口](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/cache_utils.py) · [Qwen3 注意力实现](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3/modeling_qwen3.py)

| 模式 | 缓存格式和计算路径 |
| --- | --- |
| `fp32` | Transformers 原生动态缓存，作为质量基线 |
| `fp16` | K/V 存 FP16，历史张量转回 FP32 用于注意力 |
| `int4` | K/V 存对称均匀 INT4 |
| `tq4_inverse` | K/V 存 4 位 TurboQuant-MSE，每一步还原历史 K/V 到原坐标 |
| `tq4_rotated` | K/V 同样存 4 位，在旋转坐标里计算注意力 |
| `fp16_k_tq4_v` | K 保留 FP16，V 用 4 位 TurboQuant-MSE |

**旋转空间计算**利用正交矩阵 `R` 的性质。`(QR)(KR)ᵀ = QKᵀ`，因此可以把本次 query 转到历史 K 的坐标系。对于注意力权重 `A`，`A(VR)Rᵀ = AV`，因此可以先在旋转空间求加权和，再旋回输出。这样每步只对新增张量和输出做旋转，省去了历史 K/V 上的密集矩阵乘法。单元测试使用 Transformers 的 Qwen3 实现核对两条路径的 logits，并验证因果掩码。

**评测口径**使用 WikiText-2 raw 测试集，固定四个不重叠的语料位置。128、512、1024 token 的前缀各自预测同一批后续 token，每个长度 48 个目标 token。以真实前文逐 token 输入模型，统计 NLL、困惑度、与 FP32 的 top-1 一致率和单步前向 p50/p95。常驻缓存字节数从实际分配的 KV 数组和共享旋转矩阵、码本计算。 [WikiText-2 数据集](https://huggingface.co/datasets/Salesforce/wikitext)

### 整模实测结果

下表使用 1,024 token 前缀、单请求和 4 个 PyTorch CPU 线程。缓存字节数在 12 个逐 token 解码步后统计，即每层已存入 1,036 个 token。困惑度来自四段固定样本的 48 个预测位置。

| 模式 | 常驻 KV（MiB） | 困惑度 ↓ | 解码 p50（ms/token） ↓ | 解码 p95（ms/token） ↓ |
| --- | ---: | ---: | ---: | ---: |
| FP32 原生 | 226.62 | 16.31 | 128.6 | 248.4 |
| FP16 K/V | 113.31 | 16.31 | 215.8 | 287.3 |
| 对称 INT4 K/V | 30.10 | 97.62 | 353.3 | 430.3 |
| TurboQuant-MSE 4 位，历史逆旋转 | 30.16 | 66.87 | 554.3 | 729.0 |
| TurboQuant-MSE 4 位，旋转空间 | 30.16 | 67.71 | 396.9 | 479.0 |
| **FP16 K / TurboQuant-MSE 4 位 V** | **71.77** | **16.34** | **306.5** | **365.9** |

![Qwen3 全模型常驻缓存容量、预测质量与解码延迟](results/inference/comparison.png)

- **相同存储格式的计算改动。** 全 4 位方案把注意力计算移到旋转空间后，p50 从 554.3 降至 396.9 ms/token，减少约 **28.4%**，常驻缓存仍为 30.16 MiB。两条路径在浮点解码中的困惑度接近，两者都高于 FP16 基线。
- **单独保护 K 的效果。** 保留 K 的 FP16 精度只压缩 V，常驻缓存对 FP16 K/V 减少 **36.7%**。困惑度从 16.31 到 16.34，与 FP32 的 top-1 预测一致率为 **97.9%**（47/48）。CPU 解码 p50 则从 215.8 增至 306.5 ms/token。这组数据展示了容量与延迟的取舍。
- **结果的适用范围。** 这是单机 CPU、单请求和 WikiText-2 小样本的逐 token 评测。常驻 KV 数值描述缓存本体与共享解码状态，进程峰值、长上下文任务准确率、GPU 吞吐是其他实验指标。

完整结果包括 [汇总表](results/inference/summary.csv)、[逐 token 原始记录](results/inference/decode_steps.csv)、[每次预填充与缓存记录](results/inference/windows.csv) 和 [实验配置](results/inference/manifest.json)。

### 本地 CUDA 对照

`cuda_benchmark.py` 使用 FP16 权重和 PyTorch SDPA，依次运行原生 FP16 缓存和 FP16 K / 4 位 TurboQuant-MSE V。缓存码字、尺度、旋转和解包均留在 CUDA 设备上。每个相同的测试窗口对两种配置使用相同的前缀与后续 token。单独记录同一中文提示词的实际生成文本。

在独立 Python 3.12 环境安装 CUDA 版 PyTorch 后，可直接运行下列命令。已有权重和 WikiText-2 文件时，可用 `--model-dir` 和 `--dataset-file` 选择本地文件。 [PyTorch CUDA 安装文档](https://pytorch.org/get-started/previous-versions/)

```powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-inference.txt
python cuda_benchmark.py --stream-demo
```

汇总中的首 token 时间包括预填充、选取首 token 和 CUDA 同步。解码速度用固定测试续写的逐 token 实测时间计算。常驻 KV 字节数包括本方案的共享码表和旋转矩阵。峰值显存来自 PyTorch 的已分配内存计数。

**RTX 5060 Laptop GPU 实测**使用 CUDA 12.8、FP16 模型权重和单请求。表格每格为原生 FP16 / 混合精度，同一上下文长度下各统计 48 个预测位置。

| 前缀 token | 首 token 中位数（ms） | 解码（tokens/s） | 常驻 KV（MiB） | 峰值已分配显存（MiB） |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 54.0 / 56.0 | 34.9 / 24.8 | 57.8 / 36.6 | 1,263 / 1,259 |
| 2,048 | 570.6 / 536.3 | 34.6 / 25.4 | 225.8 / 143.0 | 2,062 / 1,994 |
| 4,096 | 2,024.3 / 2,072.6 | 22.2 / 19.5 | 449.8 / 284.7 | 4,163 / 4,008 |

在 4,096 token 前缀下，混合精度把常驻 KV 缓存缩小约 **36.7%**。困惑度为 9.87，原生 FP16 为 9.94，逐 token top-1 一致率为 95.8%（46/48）。当前 PyTorch 实现每步在 GPU 上解包历史 V，三组测试中混合精度的解码吞吐均低于原生 FP16。

查看 [CUDA 汇总表](results/cuda/summary.csv)、[逐 token 原始记录](results/cuda/decode_steps.csv)、[实验配置](results/cuda/manifest.json) 和 [短提示词的生成对照](results/cuda/demo.json)。

## 单层诊断

Qwen3-0.6B 第 13 层（代码索引 12），K 和 V 同时量化。误差以原始 FP32 张量的注意力结果为参考，越低越好。表内对中文、英文、代码三个输入取平均，旋转方法还对三个种子取平均。

| 4 位方法 | Q·K 分数相对 RMSE | Attention 输出相对 RMSE | K/V 载荷占 FP16 比例 |
| --- | ---: | ---: | ---: |
| 对称均匀量化 | 35.56% | 55.84% | 26.56% |
| 旋转后均匀量化 | 12.49% | 21.92% | 26.56% |
| TurboQuant-MSE | **10.71%** | **19.65%** | **26.56%** |

![Qwen3 不同位宽与量化对象的注意力输出误差比较](results/qwen3-comparison.png)

- 在这三个输入上，4 位 TurboQuant-MSE 的输出误差比均匀量化低约 **64.8%**。旋转后均匀量化已获得大部分改善，球面码本把 21.92% 进一步降至 19.65%。
- 固定 TurboQuant-MSE 为 4 位，单独量化 K 和 V 的输出误差分别为 **18.96%** 和 **5.92%**。这说明在所测层上，K 的误差经由打分和 softmax 传播，对输出的影响更大。
- 输入分布会改变旋转的收益。4 位均匀量化在高斯样本上旋转前后的输出误差分别是 16.47% 和 16.44%，在含离群维度的样本上则是 59.85% 和 24.98%。含离群维度的样本沿每 16 个坐标取一个坐标，将 K/V 对应值乘以 8。
- 128 维的每行 K 或 V 实际存储 64 字节码字和 4 字节 FP32 尺度或范数，合计 68 字节，FP16 基线为 256 字节。TurboQuant-MSE 解码还共享 65,600 字节的旋转矩阵和码本。把这笔固定开销也计入，三个 Qwen 样本的存储约为 FP16 的 **33.4%–33.6%**。

原始记录和实验配置见 [metrics.csv](results/metrics.csv) 与 [manifest.json](results/manifest.json)。

## 复跑

需要 Python 3.11 或更新版本。在解压后的项目目录打开 PowerShell，运行下列命令。项目随附约 6.4 MB 的张量快照，安装依赖后可以离线复跑评测。使用单线程便于比较 CPU 时间。

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
& .\.venv\Scripts\python.exe -m unittest -v
& .\.venv\Scripts\python.exe benchmark.py
& .\.venv\Scripts\python.exe plot_results.py
```

快速试跑可用 `python benchmark.py --source synthetic --bits 4 --timing-repeats 0 --out quick-results`。只复跑 Qwen 可用 `--source qwen`。默认完整实验包含 448 条记录，同一台机器用相同版本重跑时，误差和存储结果可比较，计时会随负载浮动。

### 复跑整模推理

整模加载在 Windows、Python 3.12 和 CPU PyTorch 上验证过。模型权重下载约 1.5 GB，WikiText-2 测试集约 0.73 MB。先执行上面的环境创建步骤，再安装下面的依赖。脚本默认按固定版本从 Hugging Face 下载。已有本地文件时，可以分别传 `--model-dir` 和 `--dataset-file` 使用本地缓存。

```powershell
& .\.venv\Scripts\python.exe -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r requirements-inference.txt
& .\.venv\Scripts\python.exe -m unittest -v
& .\.venv\Scripts\python.exe run_inference.py --mode fp16_k_tq4_v --new-tokens 32 --prompt "用两句话解释 KV Cache。"
& .\.venv\Scripts\python.exe evaluate_inference.py --contexts 128 --windows 1 --steps 3 --out results/smoke
& .\.venv\Scripts\python.exe evaluate_inference.py
& .\.venv\Scripts\python.exe plot_inference.py
```

本次实测使用本地文件。权重可从 ModelScope 获取，测试集文件名为 `wikitext-2-raw-v1/test-00000-of-00001.parquet`。整模脚本会校验两个文件的 SHA-256。想先测混合精度时，可以给评测脚本传 `--modes fp32 fp16 fp16_k_tq4_v`。 [ModelScope 模型](https://www.modelscope.cn/models/Qwen/Qwen3-0.6B) · [固定版本的 WikiText-2 测试集](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)

### 从权重重新提取张量

这一环节需要下载约 1.5 GB 模型文件，并安装 CPU PyTorch 与 Transformers。项目使用官方 checkpoint 的固定提交 `167b8104f88905a951069f5f95f9776908da5f68`。随附快照来自 ModelScope 上的同一份权重，下载文件的 SHA-256 与 Hugging Face 发布值一致。 [Qwen3-0.6B 官方权重](https://huggingface.co/Qwen/Qwen3-0.6B/blob/167b8104f88905a951069f5f95f9776908da5f68/model.safetensors)

```powershell
& .\.venv\Scripts\python.exe -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install "transformers==4.57.3"
& .\.venv\Scripts\python.exe extract_qwen.py --output data/qwen3_layer12.npz
```

若权重已下载到本地目录，可传 `--model-dir <目录>`。该目录包含 `model.safetensors`、`config.json`、`tokenizer.json` 和 `tokenizer_config.json`。提取脚本会校验本地权重的 SHA-256。

## 实验设计

1. 对称均匀量化为每个向量存一个 FP32 尺度。旋转消融复用同一随机旋转，用相同位宽做均匀量化。TurboQuant-MSE 存 FP32 向量范数，将归一化向量旋转后用 Lloyd–Max 球面码本编码。码本分桶质心由球面坐标分布的数值积分求得。
2. 量化索引真实打包为字节数组，再解包、反量化并复算注意力。对比分数时只统计因果掩码允许的 Q·K 项。输出按原始 GQA 分组计算，相对 RMSE 等于误差的 L2 范数除以参考值的 L2 范数。
3. 在 128 和 512 token 的合成张量上检查分布敏感性。真实输入为 [三段固定文本](data/prompts.json)，长度为 235、235、229 token，每段取最后 24 个 query 和完整 K/V。使用 Transformers eager 路径提取 RoPE 后的 Q/K 和 GQA 展开前的 V。NumPy 复算的原始注意力输出与框架参考值的相对 RMSE 小于 `4.5e-7`。 [Transformers Qwen3 实现](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3/modeling_qwen3.py)

单层诊断的范围是论文的 MSE 量化路径、注意力误差和单张量 CPU 打包开销。整模实验使用上面的独立评测口径。 [论文方法与实验](https://arxiv.org/html/2504.19874v1#S3)

## 代码入口

| 文件 | 用途 |
| --- | --- |
| `quantization.py` | 位打包、旋转、码本与均匀量化 |
| `attention.py` | 带因果掩码的 GQA 和误差计算 |
| `benchmark.py` | 合成与真实张量实验、消融、计时、CSV 输出 |
| `extract_qwen.py` | 提取真实张量并与 Transformers 参考值交叉校验 |
| `test_experiment.py` | 位布局、量化、GQA 和真实张量回归测试 |
| `plot_results.py` | 从 CSV 重新生成实验图 |
| `inference_cache.py` | 写入打包缓存、混合精度、旋转空间注意力 |
| `run_inference.py` | 实际自回归生成 |
| `evaluate_inference.py` | 固定测试集上的逐 token 整模评测 |
| `test_inference_cache.py` | 缓存、logits 和掩码回归测试 |
| `plot_inference.py` | 整模缓存、质量与延迟图 |
| `cuda_cache.py` | GPU 原生码字、缓存追加与旋转空间 SDPA |
| `cuda_benchmark.py` | 本地 GPU 的缓存 A/B 压测与生成样例 |
