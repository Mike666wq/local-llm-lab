# 基准测试

## 测试环境

| 项目 | 配置 |
|---|---|
| CPU | Intel Core i9-13980HX（24 核 32 线程） |
| GPU | NVIDIA RTX 4060 Laptop，**8188 MiB VRAM** |
| 内存 | 32 GB DDR5 |
| 存储 | NVMe SSD，D 盘 300 GB |
| 系统 | Windows 11 (10.0.26300) |
| 驱动 | NVIDIA 596.36，CUDA 13.5 |
| 电源模式 | Turbo（关键，见下） |
| 引擎 | SlenderEngine 0.1.57（commit 063f25eb） |
| 模型 | Golden-Qwen4-35B-A3B-8GB-Q4.gguf（20.28 GiB，4.852 bpw） |

---

## 核心结果

### 不同电源模式的差异

这是影响最大的单一因素：

| 电源模式 | decode 速度 | 说明 |
|---|---|---|
| Silent（默认） | 28.2 tok/s | CPU 限频到 2.2 GHz |
| **Turbo** | **52.0–59.3 tok/s** | 全核放开 |

测试序列（同一 prompt，连续三次）：

```
Turbo 后：
run1: 52.0 tok/s
run2: 56.6 tok/s
run3: 59.3 tok/s
```

**提升约 2 倍。** 如果你的机器默认是静音/节能模式，这一项必须改。

### 生成速度明细

测试 prompt：`"Explain how ocean currents regulate global climate in detail."`
`max_tokens=256`，`enable_thinking=false`。

| 场景 | decode | prompt |
|---|---|---|
| 英文 256 tok（热缓存） | 52.0 – 59.3 tok/s | 104 – 117 tok/s |
| 英文 512 tok（稳态） | 44.0 – 48.8 tok/s | 19 – 57 tok/s |
| 中文生成 | 27.5 – 33 tok/s | 15 – 60 tok/s |
| Thinking 模式（754 tok 总输出） | 41.9 tok/s | — |

> 长生成速度略降是正常的——随着 KV 增长，注意力计算开销上升。

### 长上下文

| 测试 | 结果 |
|---|---|
| prompt 长度 | 96,373 tokens |
| prefill 速度 | **1,563 tok/s** |
| prefill 耗时 | 约 62 秒 |
| 该次 decode | 18.3 tok/s |
| 总耗时 | 63 秒 |

**海捞针测试**：在 96K token 的文档中 60% 位置埋入
`The secret code is BANANA-7742`，末尾提问。

结果：**正确召回 `BANANA-7742`**。

> 注意：长上下文时 decode 从 55 降到 18 tok/s。
> 这是显存紧张导致的（专家槽位被 KV 挤占）。

### 与作者数据的对比

作者在 RTX 4070 Laptop（8 GB）+ 32 GB RAM 上的数据：

| 场景 | 作者 | 本机 | 差异 |
|---|---|---|---|
| 250K 上下文 decode | 60.8 / 62.3 tok/s | 未测（预估 ~15） | 显存更紧 |
| 1 小时 agent 会话中位 | 79.5 tok/s | 未测 | — |
| 短生成（thinking off） | 77.9–97.8 tok/s | 52–59 tok/s | **-30%** |

**差距主因**：作者测试时内存几乎全空（专家缓存 16.39 GiB），
本机日常开着浏览器等（缓存只有 7.42 GiB）。

### 与 llama.cpp 对比

作者自己的对比（同硬件、同基座）：

| 指标 | Golden Qwen4 | Unsloth UD-IQ4_XS |
|---|---|---|
| 体积 | 21.77 GB | 20.52 GB |
| decode（C1 / AR / Python） | 77.9 / 78.3 / 97.8 tok/s | **86.5 / 84.9 / 108.6 tok/s** |
| WikiText-2 PPL | **5.9424** | 5.9658 |
| Arabic PPL | **13.3362** | 13.4237 |

**结论**：Unsloth 版本**快 8.5–11.1%**，Golden 版本精度略好（差异在置信区间内）。
如果你只追求速度，可以考虑 Unsloth 的量化。

---

## 资源占用

### 正常运行时

```
GPU:  6.8 – 7.8 GiB / 8.0 GiB   （显存几乎占满）
RAM:  引擎约 15–17 GB 工作集
     系统空闲 3–4 GB
```

### 关键日志行

启动完成：

```
[ready] Qwen4-35B-A3B (IQ4_XS · qwen4exp) in 20.9s | ctx 262,144 | VRAM 6.8/8.0 GiB | spec=mtp
```

专家内存预算：

```
[engine] FileExpertSource: RAM budget 7.42 GiB: 3315 of the 14.76 GiB of experts ...
```

显存槽位：

```
[engine] slenderengine: expert cache 902 slots, 2.17 GiB of VRAM
```

推理耗时（每次请求）：

```
[req] POST /v1/chat/completions 200 (stream) | prompt 34t @ 104 tok/s | gen 256t @ 61.3 tok/s | finish=stop | 4.24s
```

---

## 复现方法

```bash
# 1. 确认服务就绪
curl -s http://127.0.0.1:8090/v1/status | python -c "import json,sys; print(json.load(sys.stdin)['state'])"
# 应输出 ready

# 2. 预热（第一次请求会加载专家，不代表稳态）
curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"warmup"}],"max_tokens":32}' > /dev/null

# 3. 正式测试
python scripts/bench.py --url http://127.0.0.1:8090 --rounds 5
```

### 为什么必须预热

冷启动时专家都在 SSD 上，第一次请求的 decode 可能只有 14 tok/s。
跑 2–3 次后，热门专家进入 RAM 缓存，速度才稳定。

日志里的 `(29 cached)` 就是缓存命中：

```
prompt 34t (29 cached) @ 104 tok/s | gen 256t @ 61.3 tok/s
```

---

## 未测试的部分

诚实标注：

- **RTX 50 系列**（sm_120a）：需要 CUDA ≥ 13.0，作者未实测，我也没设备
- **多 GPU**：引擎支持 `--expert-cache-device1..3`，未验证
- **Linux**：作者的原始测试环境，理论上更快（无 WDDM 开销）
- **纯 CPU**：不可行（35B 全量计算太慢）
- **250K+ 上下文真实稳定性**：只测到 96K

---

## 测速脚本

见 `scripts/bench.py`。基本用法：

```bash
python scripts/bench.py                        # 默认测 3 轮
python scripts/bench.py --rounds 10            # 测 10 轮
python scripts/bench.py --tokens 512           # 每轮生成 512 token
python scripts/bench.py --url http://192.168.31.200:8090   # 测局域网
```
