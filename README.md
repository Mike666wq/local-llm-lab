# local-llm-lab

本地大模型部署与调优实验套件。

## 模型目录

| 模型与部署说明 | 用途 | 本机数据目录（与仓库平级） |
| --- | --- | --- |
| [Golden Qwen4-35B-A3B](docs/setup.md) | 对话与工具调用 | `Golden-Qwen4-8GB/` |
| [Qwen3-ASR-1.7B](models/qwen3-asr-1.7b/) | 录音转写 | `Qwen3-ASR-1.7B/` |
| [Qwen3-Embedding-0.6B](models/qwen3-embedding-0.6b/) | 文本向量与检索 | `Qwen3-Embedding-0.6B/` |
| [bge-reranker-base](models/bge-reranker-base/) | 本机中文神经重排 | `bge-reranker-base/` |

本仓库保存部署配置、启动脚本和可重复执行的测试。将权重、运行环境、录音和本机测试结果放在对应的数据目录中。Windows 示例根目录为 `D:\LLM`。Golden 原有的 `scripts/`、`proxy/` 和 `docs/` 路径保持兼容。

ASR 和向量服务独立启动时分别直接监听 `0.0.0.0:18081` 和 `0.0.0.0:18082`，所有可达 IPv4 接口均可访问，无来源限制和 API 密钥。仅在可信网络使用。Reranker 默认只监听回环 `127.0.0.1:18083`，支持独立 Bearer 密钥与来源 IP 允许列表；用于跨机访问时必须配置两者，禁止公网暴露。使用 [mcp_llm](https://github.com/Mike666wq/mcp_llm) 按需调度时，由管理器常驻监听 18081/18082/18083，不要再单独启动脚本。管理器通过 `ASR_BIND`、`ASR_PORT`、`RERANK_HOST`、`RERANK_PORT` 和 llama.cpp 启动参数将推理进程放在回环端口 19081、19082、19083；模型权重、日志和测试结果仍保存在各自的数据目录。辅助模型可以同时驻留，但与大模型 Golden Qwen4 互斥。切换已有知识库前，请对比新旧服务的分词、截断、归一化和检索结果。

---

## Golden Qwen4-35B-A3B

> 在 8 GB 显存上跑 35B 模型：一次架构剖析

> 不是"怎么装"的教程，而是**为什么这能成立**。

一个 350 亿参数的模型，参数量是显存的 4 倍多，却能在 8 GB 的消费级笔记本显卡上
跑到 52–59 tok/s。这件事能成，靠的是三层设计的叠加：

1. **模型侧**：MoE 稀疏激活 + 分层精度量化
2. **引擎侧**：专家分页 + PCIe 预取 + 投机解码
3. **系统侧**：内存/显存/NVMe 的三级缓存金字塔

理解这三层，比记住任何调参命令都重要——因为调参本质上是在这三层的约束下找平衡。

---

## 一、模型：为什么 35B 只需要 3B 的算力

### 真实的模型结构

从 GGUF 元数据里读出来的（不是猜的）：

```
模型名        Qwen4-35B-A3B
层数          41
专家数        256 / 层
每 token 激活  8 个专家
专家 FFN 宽度  512
共享专家宽度   512
隐藏维度      2048
注意力头      16 Q / 2 KV   ← GQA，4:1
原生上下文     1,048,576     ← 1M
```

关键在于 **256 选 8**。

### 稀疏激活意味着什么

传统稠密 35B 模型，每个 token 要过所有 FFN 权重：

```
计算量 ∝ 35B 参数
显存需求 ∝ 35B × 精度
```

MoE 则是每个 token 只激活 8/256 的专家：

```
计算量 ∝ 8/256 × 专家参数 ≈ 3B 等效
显存需求 ∝ 全部 35B 参数（仍要能读到）
```

**这就是全部魔法的一半**：算力需求降到 1/12，但存储需求一点没少。

于是问题从"算不动"变成了"装不下"——这是一个**存储/带宽问题，不是算力问题**。
而这恰好是可以用缓存层次解决的。

> 实测印证：nvidia-smi 显示 GPU 利用率只有 **17%**，功耗 16W。
> 卡在等数据，不是在算。

### 分层精度量化：省在该省的地方

20.27 GiB 的权重不是均匀压缩的。实际分布：

| 精度 | 张量数 | 体积 | 保的是什么 |
|---|---:|---:|---|
| **Q8_0** | 424 | 2.27 GiB | 输出头、attention、SSM、超连接 |
| **Q4_K** | 45 | 6.33 GiB | 被路由的 MoE 专家 |
| **IQ4_XS** | 65 | 8.24 GiB | 大块专家权重 |
| **Q5_K** | 12 | 2.06 GiB | 中间敏感层 |
| **Q6_K** | 5 | 1.21 GiB | token embedding + 末层边缘专家 |
| **F32** | 335 | 0.09 GiB | norms / routers（极小但必须准） |
| **BF16** | 24 | 0.07 GiB | indexer / PLE |

**设计逻辑**：

- 只出现一次的层（embedding、输出头、attention）→ 高精度，因为它们是"共享路径"，
  量化误差会被每个 token 放大
- 被路由的专家 → 低精度，因为每个 token 只走 8 个，误差被稀释，且激活频率高的专家
  会自然获得更多"曝光"
- norms 和 routers → F32，因为路由决策错一个专家，整层输出就偏了

平均 **4.852 bpw**（bits per weight）。这个数字不是随便取的，
是在"体积能塞进 8 GB 的流式预算"和"精度不崩"之间算出来的。

作者自己对比过 Unsloth 的 `UD-IQ4_XS`（4.57 bpw，20.52 GB）：
Golden 多花 1.26 GB 换了精度，PPL 差异在置信区间内，速度反而慢 8.5–11%。
**这是一个明确的取舍，不是谁更"好"。**

---

## 二、引擎：把"装不下的权重"变成"流动的数据"

这是整个方案里最精妙的部分。核心思路：

> **把显存当成 L1，内存当 L2，NVMe 当 L3。**
> 用 CPU 的缓存层次理论，去管理神经网络权重。

### 2.1 专家常驻 + 分页

引擎把 14–16 GiB 的专家权重分成两类：

- **常驻集（resident complement）**：按激活频率排序，能塞进 RAM 的部分留在内存
- **冷专家**：留在 NVMe，按需读

我机器上的实际日志：

```
[engine] FileExpertSource: RAM budget 9.04 GiB:
         4253 of the 14.35 GiB of experts the GPU cache does not hold,
         by profile rank; the rest are read through the OS file cache
```

**这就是性能的核心变量**：9.04 GiB 常驻 → 31 tok/s；16.39 GiB 全常驻 → 55 tok/s。

`expert_profile` 文件记录的就是每个专家的激活频率排序，
这就是"哪些专家值得留在内存里"的答案。

### 2.2 PCIe 预取：把等待藏起来

如果只是"缺失就读取"，那么每个 token 都要等 NVMe → RAM → VRAM 的传输，
速度会掉到个位数。

引擎用了两招来自 SGLang 的 Paged Experts 思路：

**① 侧流重叠（`SLENDER_PCIE_OVERLAP`，默认开）**

用一条独立的 CUDA 流、窄 grid（少量 CTA，不抢计算 SM）拷贝专家数据，
同时主流派在算已在显存里的专家。用 graph event 保证拷贝完成才读。

实测收益：Q8_0 上 +7.5%（60.61 → 65.13 tok/s）。

**② 层间预测预取（`SLENDER_EXPERT_LOOKAHEAD`，默认关）**

第 L 层在算的时候，用 L 层的残差状态过一遍 L+1 层的 router 权重，
**预测** L+1 层会用到哪些专家，提前拷过去。

这需要一个轻量 GEMV + Top-K 投票，大约 **7 µs/层**，零寄存器溢出。

为什么默认关？因为在 PCIe 4.0 x8 上预测精度只有 38–41%，
猜错的拷贝会白白吃掉总线带宽。**只有 PCIe x16 / Gen5 才值得开。**

> 这是很诚实的工程判断：不是"有就用"，而是"带宽不够就别浪费"。

### 2.3 缓存替换策略：SLRU 而不是 LRU

普通的 LRU 在 MoE 场景下有问题：专家访问是**长尾分布**，
少数热门专家被反复访问，偶尔来个冷门专家就把热门挤出去了。

引擎用 **Segmented SLRU**：

```
┌─────────────────────────┬──────────┐
│  LFU-decay 保护区 ~90%   │ LRU 尾部 10% │
│  （热门专家，带衰减）      │（新来的先进这）│
└─────────────────────────┴──────────┘
```

配合 `SLENDER_WRITE_THROUGH_TAIL=1`：刚从 PCIe 读进来的专家
优先进入尾部队列，这样下一个 token 还能命中。

### 2.4 投机解码：一次猜多个 token

MoE 的另一个痛点是**每生成一个 token 就要做一次专家路由**，
每次都可能有 cache miss。

`--spec 4` 启用 MTP（Multi-Token Prediction）投机解码：

```
draft head 快速猜 4 个 token（用轻量 head，不走完整 MoE）
     ↓
完整模型一次性验证这 4 个（一次前向，共享同一批专家）
     ↓
接受匹配的前缀，丢弃其余
```

**收益**：如果 4 个里中了 3 个，就相当于用 1 次专家加载生成了 3 个 token。

实测日志：`suffix drafts: 5 windows, 5 of 5 drafts accepted`——全中。

### 2.5 KV 缓存：262K 上下文的代价

KV 缓存是另一个显存黑洞。262K 上下文的 KV 如果用 FP16 存，要几十 GB。

引擎的做法：

- **nvfp4 量化**：KV 压到 4 bit
- **`--kv-resident N`**：只把 N 个 cell 常驻显存，其余流式
- **`--kv-grow`**：按实际请求长度动态分配

我的配置 `kv_resident: 4096` 意味着只常驻 4096 个 cell，
省下的显存全给专家缓存。**这是速度和上下文长度的直接交换**：

| kv_resident | 专家槽位 | 空闲显存 |
|---:|---:|---:|
| 32768 | 327 | 265 MiB ⚠️ |
| 16384 | 1310 | — |
| 8192 | 1560 | — |
| **4096** | **902** | **1290 MiB** ✅ |

> 注意 4096 时槽位反而少了——因为槽位不只受 KV 影响，
> 还有 `vram_reserve` 等其他因素。这就是为什么必须实测，不能推算。

---

## 三、系统：三级缓存金字塔的实际表现

把上面两层放一起看：

```
                    ┌──────────────┐
   L1: VRAM 8 GB    │ 固定层 ~5 GB │  attention/embedding/output（始终在）
                    │ 专家缓存 2 GB │  ~900–1500 个槽位（动态）
                    │ KV 缓存      │  nvfp4 压缩
                    └──────────────┘
                            ↑ PCIe ~12 GB/s
                    ┌──────────────┐
   L2: RAM 32 GB    │ 专家常驻 9–16 GB │  按激活频率排序
                    │ 系统/应用        │
                    └──────────────┘
                            ↑ NVMe ~5 GB/s
                    ┌──────────────┐
   L3: NVMe         │ 冷专家         │  剩余权重
                    └──────────────┘
```

### 实测的命中率

日志里能看到真实数据：

```
KV streaming: 99.01% of 50480 block reads hit VRAM
```

KV 命中率 99%——说明 `kv_resident` 的设置基本够用。

专家命中率没直接打印，但可以从内存预算反推：
9.04 / 14.35 ≈ **63% 常驻**，剩下 37% 每次都要从 NVMe 读。

### 瓶颈在哪：实测证据

```bash
nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv
# 17 %, 16.84 W
```

**GPU 利用率 17%，功耗 16W（满载约 100W）。**

这说明瓶颈完全不在算力，而在等数据。所以：

| 优化手段 | 收益 | 原因 |
|---|---|---|
| 电源模式 Silent→Turbo | **+96%** | CPU 线程跑得快 → 喂数据快 |
| 内存 9→16 GiB | **+77%** | 命中率 63%→100%，省掉 NVMe 往返 |
| 降 kv_resident | +54% | 腾显存给专家缓存 |
| 加第二块 SSD | +17% | 双通道读，带宽翻倍 |

**注意：没有一项是"让 GPU 算得更快"。** 全部是"让数据到得更快"。

这就是理解架构的意义——不懂这个，你会去调 GPU 频率、
换更好的散热，全都是白费力气。

---

## 四、代价与边界

诚实的话：

### 1. 这是"能跑"，不是"好用"

| 对比对象 | 速度差距 |
|---|---|
| 同机器上的 7B/8B 稠密模型 | 慢 2–3 倍（但上下文长 8–32 倍） |
| 云端旗舰 API | 慢 10–50 倍，但免费、隐私、无限额 |
| 作者在 RTX 4070 + 满内存 | 慢约 30%（内存被占） |

### 2. 262K 是"装得下"，不是"跑得动"

| 上下文 | decode 速度 | 体感 |
|---|---|---|
| 1K | 55 tok/s | 流畅 |
| 32K | ~40 tok/s | 可接受 |
| 96K | 18 tok/s | 明显卡 |
| 200K+ | <10 tok/s | 只能说"能用" |

prefill 也不便宜：96K prompt 花了 63 秒。

### 3. 内存是硬约束

16 GB 机器不可用（会疯狂 swap）。
32 GB 是下限，且**日常开着浏览器就会掉 40%**。

### 4. 冷启动慢

- 首次编译引擎：40–60 分钟
- 首次启动（建 pack）：约 60 秒
- 之后每次启动：约 20 秒
- 每次请求的前 2–3 次：慢（专家预热）

---

## 五、这套架构能推广到哪里

这个思路（**MoE + 分层量化 + 分页专家 + 投机解码**）不是这一个模型的专利：

| 条件 | 能否用 |
|---|---|
| 任何 MoE 模型（DeepSeek-MoE、Mixtral、Qwen-MoE 系列） | ✅ 同样的方法 |
| 稠密模型（Llama-70B 等） | ❌ 没有稀疏性可利用 |
| 显存 < 8 GB（如 6 GB） | ⚠️ 勉强，需要更激进降精度 |
| 内存 < 32 GB | ❌ 专家装不下，频繁 NVMe 往返 |
| 没有 NVMe（机械盘） | ❌ 带宽差一个数量级 |

**判断标准**：看模型是否满足 `激活参数 << 总参数`。
这个比值越大，越适合这套方案。

Qwen4-35B-A3B 的比值是 3/35 ≈ **8.6%**，非常激进。
如果一个 MoE 是 30/100（30%），收益就没这么夸张。

---

## 六、快速开始（想自己跑的话）

详细步骤见 [docs/setup.md](docs/setup.md)。三步：

```bash
# 1. 下载（31 GB）
python scripts/download_model.py --dir ./Golden-Qwen4-8GB

# 2. 编译引擎（40-60 分钟）
#    见 docs/setup.md

# 3. 启动
scripts/slender_server.bat      # Windows
# 或 scripts/start.sh           # Linux
```

**硬件门槛**：8 GB VRAM + 32 GB RAM + NVMe + 40 GB 空闲磁盘。

---

## 文档

### Golden Qwen4-35B-A3B（当前）

| 文件 | 内容 |
|---|---|
| [docs/architecture.md](docs/architecture.md) | 架构深入：每个子系统的实现细节 |
| [docs/tuning.md](docs/tuning.md) | 调参手册：参数之间的权衡关系 |
| [docs/agent-tuning.md](docs/agent-tuning.md) | Agent 工作流调优（工具调用、超时、thinking） |
| [docs/troubleshooting.md](docs/troubleshooting.md) | 13 个具体故障及解法 |
| [docs/benchmarking.md](docs/benchmarking.md) | 测试方法与完整数据 |
| [docs/setup.md](docs/setup.md) | 从零安装的完整步骤 |
| [bench/results.md](bench/results.md) | 每一次实测的原始记录 |

### Qwen3-ASR-1.7B、Qwen3-Embedding-0.6B 与 bge-reranker-base（已部署）

| 模型 | 文档 | 协议与特性 |
| --- | --- | --- |
| [Qwen3-ASR-1.7B](models/qwen3-asr-1.7b/README.md) | 语音转写 | Transformers；最多 2 小时 / 512 MiB，自动分段，片段级时间戳，SRT/VTT，自适应二分与提前复读保护；支持 `ASR_BIND`、`ASR_PORT`、`ASR_DEVICE` |
| [Qwen3-Embedding-0.6B](models/qwen3-embedding-0.6b/README.md) | 文本向量 | llama.cpp CPU、GGUF Q8_0；2048 上下文，1024 维，单位范数；支持 `EMBEDDING_BIND` |
| [bge-reranker-base](models/bge-reranker-base/README.md) | 中文神经重排 | XLM-RoBERTa，MIT；Open WebUI External Reranker 兼容 `/v1/rerank`，GPU FP16 显存上限与空闲卸载，回环默认 + 可选密钥/来源允许列表 |

辅助模型采用 `models/<模型名>/` 存放脚本、说明与测试的目录约定，权重、runtime、日志和实测报告放在仓库外的同级数据目录。这样方便与原有的 Golden 目录平级管理，也不会把大文件提交到 Git。

---

## 参考

- 模型量化：[Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF](https://huggingface.co/Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF)
- 底座模型：[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Apache-2.0）
- 推理引擎：[rafid-dev/SlenderEngine](https://github.com/rafid-dev/SlenderEngine)
  （fork 自 [Niko1221/Strata](https://github.com/Niko1221/Strata)）
- 分页专家思路来源：[SGLang Paged Experts](https://github.com/sgl-project/sglang)
- 备用引擎：[llama.cpp](https://github.com/ggml-org/llama.cpp) b13032+

## License

文档与脚本 MIT。模型权重与引擎遵循各自上游许可。
