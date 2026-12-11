# 原始测试数据

本目录保存每次调优前后的实测结果，供对照和复现。

机器：RTX 4060 Laptop 8 GB + 32 GB RAM + i9-13980HX + NVMe

---

## 2026-12-11 调优全过程

按时间顺序。每一行都对应一次真实请求，`timings` 字段直接来自引擎响应。

### 阶段 1：首次跑通（电源 Silent，显存吃紧）

| 配置 | decode |
|---|---|
| 默认 preset，kv_resident=32768，vram_reserve=1024 | 14.1 tok/s（首次，冷） |
| 同上，第 2 次 | 17.0 |
| 同上，第 3 次 | 28.2 |
| 同上，第 4 次 | 28.7 |

**结论**：冷启动极慢，需要 2–3 次请求预热。稳态约 28 tok/s。

```
[req] POST /v1/chat/completions 200 | prompt 37t @ 14 tok/s | gen 10t @ 14.1 tok/s
[req] POST /v1/chat/completions 200 | prompt 37t @ 31 tok/s | gen 75t @ 17.0 tok/s
[req] POST /v1/chat/completions 200 | prompt 37t (32 cached) @ 55 tok/s | gen 72t @ 28.2 tok/s
[req] POST /v1/chat/completions 200 | prompt 37t (32 cached) @ 51 tok/s | gen 75t @ 28.7 tok/s
```

### 阶段 2：降低 kv_resident + 提高 VRAM 预留

`kv_resident` 32768 → 16384，`vram_reserve` 1024 → 512

| 轮次 | decode |
|---|---|
| 1 | 19.4 |
| 2 | 29.8 |
| 3 | 43.3 |
| 4 | 37.4 |

**结论**：专家槽位从 327 增加到 1310，速度提到约 43 tok/s。

### 阶段 3：512 token 长生成

| 轮次 | decode | tokens |
|---|---|---|
| 5 | 29.5 | 512 |
| 6 | 44.2 | 512 |
| 7 | 44.0 | 512 |
| 8 | 48.8 | 512 |

**结论**：长生成稳态 44–49 tok/s。

### 阶段 4：电源模式切换（最大提升）

```
powercfg /setactive 6fecc5ae-f350-48a5-b669-b472cb895ccf   # Turbo
```

| 轮次 | decode | prefill |
|---|---|---|
| 1 | **52.0** | 91 |
| 2 | **56.6** | 104 |
| 3 | **59.3** | 117 |

**结论**：Silent → Turbo，28 tok/s 提升到 52–59 tok/s，接近翻倍。

### 阶段 5：长上下文验证

```
prompt_tokens: 96,373
prefill: 1,563 tok/s
decode: 18.3 tok/s
wall: 62.28s
```

海捞针：`BANANA-7742` 在 60% 位置，**正确召回**。

### 阶段 6：最终调优参数

`kv_resident` → 4096，`vram_reserve` → 1408

| 项 | 值 |
|---|---|
| VRAM 使用 | 6.8 / 8.0 GiB |
| VRAM 空闲 | 1290 MiB（健康） |
| 专家槽位 | 902 |
| 启动耗时 | 20.4s |

---

## 2026-12-12 仓库整理时复测

系统当时有其他程序运行（浏览器等），内存不如测试时充裕：

```
round   decode   prefill   tokens     wall
    1    29.2t     66.3t      128    7.98s
    2    34.4t     84.5t      128    7.05s
    3    29.4t     64.8t      128    7.78s
mean     31.0t     71.9t              7.61s
stdev     2.9t
```

**观察**：比峰值低约 40%。引擎日志显示：

```
RAM budget 9.04 GiB: 4253 of the 14.35 GiB of experts
```

对比最优状态（内存全空时）：

```
RAM budget 16.39 GiB: 全部专家常驻
```

**这就是内存对速度影响的直接量化**：可用内存从 16.4 → 9.0 GiB，
速度从 55 → 31 tok/s。

---

## 复现你的数据

```bash
python scripts/bench.py --rounds 5 --tokens 256
```

把输出存到这里，方便对比。

---

## 对照表：什么在影响速度

| 变量 | 从 → 到 | 速度变化 |
|---|---|---|
| 电源模式 | Silent → Turbo | 28 → 55 tok/s (**+96%**) |
| 专家内存预算 | 9.0 → 16.4 GiB | 31 → 55 tok/s (**+77%**) |
| kv_resident | 32768 → 16384 | 28 → 43 tok/s (+54%) |
| 冷 → 热 | 首次 → 第 3 次 | 14 → 28 tok/s (+100%) |
| 上下文长度 | 34 tok → 96K tok | 55 → 18 tok/s (**-67%**) |

**优先做前两项**，收益最大且不牺牲任何东西。
