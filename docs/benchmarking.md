# 基准测试

## 测试环境

| 项目 | 配置 |
|---|---|
| CPU | Intel Core i9-13980HX（24 核 32 线程） |
| GPU | NVIDIA RTX 4060 Laptop，**8188 MiB VRAM** |
| 内存 | 32 GB DDR5 |
| 存储 | NVMe SSD |
| 系统 | Windows 11 (10.0.26300) |
| 驱动 | NVIDIA 596.36 / CUDA 13.5 |
| 电源 | **Turbo**（关键） |
| 引擎 | SlenderEngine 0.1.57（063f25eb） |
| 模型 | Golden-Qwen4-35B-A3B-8GB-Q4.gguf（20.27 GiB，4.852 bpw） |

---

## 核心结果

### 电源模式的决定性影响

同一 prompt、连续三次：

| 电源模式 | decode |
|---|---|
| Silent（默认） | 28.2 tok/s |
| **Turbo** | **52.0 / 56.6 / 59.3 tok/s** |

**提升 96%。** 原因是 MoE 解码需要 CPU 线程参与专家调度和 PCIe 拷贝，
CPU 被限频时喂数据就跟不上。

这也印证了 GPU 利用率只有 17%——瓶颈完全在数据供给。

### 生成速度

prompt: `"Explain how ocean currents regulate global climate in detail."`
`max_tokens=256`，`enable_thinking=false`

| 场景 | decode | prefill |
|---|---|---|
| 英文 256 tok（热） | 52.0 – 59.3 | 104 – 117 |
| 英文 512 tok（稳态） | 44.0 – 48.8 | 19 – 57 |
| 中文 | 27.5 – 33 | 15 – 60 |
| Thinking（754 tok 总） | 41.9 | — |

长生成略降是正常的——KV 增长使注意力开销上升。

### 长上下文

| 指标 | 值 |
|---|---|
| prompt | 96,373 tok |
| prefill | **1,563 tok/s** |
| prefill 耗时 | 62 s |
| decode | 18.3 tok/s |
| 总耗时 | 63 s |

**海捞针**：96K 文档 60% 位置埋 `BANANA-7742`，末尾提问 → **正确召回**。

> decode 从 55 掉到 18 是因为显存紧张：长上下文的 KV 挤占了专家槽位。
> 这就是 [architecture.md](architecture.md) 里说的"KV 与专家缓存竞争"的具体体现。

### 与作者数据对比

作者在 RTX 4070 Laptop 8 GB + 32 GB RAM（几乎全空）：

| 场景 | 作者 | 本机 | 差异 |
|---|---|---|---|
| 250K decode | 60.8 / 62.3 | 未测（预估 ~15） | — |
| 1h agent 中位 | 79.5 | 未测 | — |
| 短生成 | 77.9–97.8 | 52–59 | **-30%** |

**差距的唯一解释是内存**：作者专家常驻 16.39 GiB，本机 9.04 GiB。

### 与 Unsloth 量化对比（作者数据）

| | Golden Qwen4 | Unsloth UD-IQ4_XS |
|---|---|---|
| 体积 | 21.77 GB | 20.52 GB |
| decode | 77.9 / 78.3 / 97.8 | **86.5 / 84.9 / 108.6** |
| WikiText-2 PPL | **5.9424** | 5.9658 |
| Arabic PPL | **13.3362** | 13.4237 |

PPL 差异的 95% CI 跨零。**纯要速度，选 Unsloth。**

---

## 资源占用

### 稳态

```
GPU:  6.8 – 7.8 GiB / 8.0 GiB
RAM:  引擎工作集 15–17 GB，系统空闲 3–4 GB
```

### 关键日志行

```bash
# 启动完成
[ready] Qwen4-35B-A3B (IQ4_XS · qwen4exp) in 20.9s | ctx 262,144 | VRAM 6.8/8.0 GiB | spec=mtp

# 专家内存预算（决定速度的核心变量）
[engine] FileExpertSource: RAM budget 9.04 GiB:
         4253 of the 14.35 GiB of experts the GPU cache does not hold

# 显存槽位
[engine] slenderengine: expert cache 902 slots, 2.17 GiB of VRAM

# KV 命中率
[engine] slenderengine serve: KV streaming:
         99.01% of 50480 block reads hit VRAM

# PCIe 分配
[engine] slenderengine serve: PCIe share: start 0.40 from 7 pool workers
```

---

## 子系统收益拆解

从引擎文档和实测得到的各子系统贡献：

| 子系统 | 收益 | 条件 |
|---|---|---|
| PCIe 侧流重叠 | +6.9–7.5% | 默认开 |
| 层间预取 | 未开（PCIe 4.0 x8 上精度仅 38–41%） | 需 x16/Gen5 |
| 投机解码（spec=4） | 命中时 1.5–2× | 默认开 |
| 双 SSD striping | +17% 文本 / +51% prompt | 需两块盘 |
| RTX 40 专用内核表 | 作者测有收益 | 默认开 |

> 注意最后一项：这是 SlenderEngine 相对上游 Strata 的核心改动之一
> ——为 `sm_89` 补了 7 个缺失的内核表。

---

## 复现

```bash
# 1. 确认就绪
curl -s http://127.0.0.1:8090/v1/status | python -c "import json,sys; print(json.load(sys.stdin)['state'])"

# 2. 跑（自带预热）
python scripts/bench.py --rounds 5 --tokens 256
```

### 为什么必须预热

冷启动时专家全在 SSD，第一次请求只有 14 tok/s。
2–3 次后热门专家进入 RAM，才到稳态。

日志里的 `(29 cached)` 就是缓存命中：

```
prompt 34t (29 cached) @ 104 tok/s | gen 256t @ 61.3 tok/s
```

---

## 未测试

诚实标注：

- **RTX 50 系列**（sm_120a）：需 CUDA ≥ 13.0，无设备可测
- **多 GPU**：引擎支持 `--expert-cache-device1..3`，未验证
- **Linux**：作者原始测试环境（理论上更快，无 WDDM 开销）
- **200K+ 上下文稳定性**：只验证到 96K
- **纯 CPU**：不可行

---

## 测量方法备注

所有 decode 速度来自响应里的 `timings` 字段（引擎自己计时）：

```json
{
  "prompt_n": 34,
  "prompt_per_second": 104.2,
  "predicted_n": 256,
  "predicted_per_second": 55.4,   ← decode 速度
  "cached_tokens": 29
}
```

不是用秒表掐的，是引擎内部的实际 token 生成速率。

`prompt_per_second` 在有 `cached_tokens` 时会虚高
（因为只算了新增部分），看 decode 更可靠。
