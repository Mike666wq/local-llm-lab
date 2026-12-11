# 原始测试数据

每一次实测记录，按时间顺序。所有速度来自引擎响应的 `timings` 字段，
不是秒表掐的。

机器：RTX 4060 Laptop 8 GB + 32 GB RAM + i9-13980HX + NVMe

---

## 2026-12-11 调优全过程

### 阶段 1：首次跑通（电源 Silent，显存吃紧）

配置：默认 preset，`kv_resident=32768`，`vram_reserve=1024`

| 请求 | decode | 说明 |
|---|---:|---|
| 第 1 次 | 14.1 | 冷启动，专家全在 SSD |
| 第 2 次 | 17.0 | 部分预热 |
| 第 3 次 | 28.2 | 稳定 |
| 第 4 次 | 28.7 | — |

```
[req] 200 | prompt 37t @ 14 tok/s | gen 10t @ 14.1 tok/s
[req] 200 | prompt 37t @ 31 tok/s | gen 75t @ 17.0 tok/s
[req] 200 | prompt 37t (32 cached) @ 55 tok/s | gen 72t @ 28.2 tok/s
[req] 200 | prompt 37t (32 cached) @ 51 tok/s | gen 75t @ 28.7 tok/s
```

**观察**：冷启动到稳态要 3 次请求。稳态 28 tok/s。

同时的显存状态：

```
nvidia-smi: 7537 / 8188 MiB used, 265 MiB free
expert cache: 327 slots
```

**327 个槽位太少**——这是 28 tok/s 的原因。

---

### 阶段 2：降低 kv_resident（腾显存给专家）

`kv_resident` 32768 → 16384，`vram_reserve` 1024 → 512

| 轮次 | decode |
|---|---:|
| 1 | 19.4 |
| 2 | 29.8 |
| 3 | **43.3** |
| 4 | 37.4 |

新日志：

```
expert cache 1310 slots, 2.17 GiB of VRAM    ← 327 → 1310
[ready] VRAM 7.6/8.0 GiB
```

**槽位 4 倍增长，速度 +54%。**

---

### 阶段 3：512 token 长生成

| 轮次 | decode | tokens |
|---|---:|---:|
| 5 | 29.5 | 512 |
| 6 | 44.2 | 512 |
| 7 | 44.0 | 512 |
| 8 | 48.8 | 512 |

**稳态 44–49 tok/s。**

---

### 阶段 4：电源模式切换 ← 最大收益

```
powercfg /setactive 6fecc5ae-f350-48a5-b669-b472cb895ccf
```

| 轮次 | decode | prefill |
|---|---:|---:|
| 1 | **52.0** | 91 |
| 2 | **56.6** | 104 |
| 3 | **59.3** | 117 |

**28 → 55，接近翻倍。** 什么都没改，只是 CPU 不再被限频。

---

### 阶段 5：长上下文验证

```
prompt_tokens: 96,373
prefill:       1,563 tok/s
prefill 耗时:  62 s
decode:        18.3 tok/s
总耗时:        62.28 s
```

海捞针结果：`BANANA-7742`（埋在 60% 位置）→ **正确召回**。

**decode 从 55 掉到 18**：长上下文的 KV 挤占显存，专家槽位减少。

---

### 阶段 6：最终配置

`kv_resident` → 4096，`vram_reserve` → 1408

```
[ready] Qwen4-35B-A3B in 20.4s | ctx 262,144 | VRAM 6.8/8.0 GiB | spec=mtp
expert cache 902 slots, 2.17 GiB
显存空闲: 1290 MiB          ← 从 265 恢复到健康
启动耗时: 20.4s
```

---

## 2026-12-12 仓库整理时复测

系统当时有其他程序运行（浏览器、IM 等），内存不如测试时充裕：

```
round   decode   prefill   tokens     wall
    1    29.2t     66.3t      128    7.98s
    2    34.4t     84.5t      128    7.05s
    3    29.4t     64.8t      128    7.78s
mean     31.0t     71.9t              7.61s
stdev     2.9t
```

引擎日志显示内存差异：

```
RAM budget 9.04 GiB: 4253 of the 14.35 GiB of experts
```

对比最优时：

```
RAM budget 16.39 GiB: 全部专家常驻
```

**量化结果：可用内存 16.4 → 9.0 GiB，速度 55 → 31 tok/s（-44%）。**

---

## 变量影响对照表

从上面所有数据归纳：

| 变量 | 变化 | 速度变化 | 相对收益 |
|---|---|---|---:|
| 电源模式 | Silent → Turbo | 28 → 55 | **+96%** |
| 专家内存预算 | 9.0 → 16.4 GiB | 31 → 55 | **+77%** |
| kv_resident | 32768 → 16384 | 28 → 43 | +54% |
| 冷 → 热 | 首次 → 第 3 次 | 14 → 28 | +100% |
| 上下文长度 | 34 → 96K | 55 → 18 | **-67%** |
| 双 SSD（作者测） | 1 → 2 块 | +17% | +17% |

**前两项是纯收益**（不牺牲任何东西），优先做。

---

## GPU 利用率证据

```
$ nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv
17 %, 16.84 W
```

RTX 4060 Laptop 满载约 100 W。现在 16 W / 17% 利用率。

**结论：瓶颈不在算力，在数据供给。** 这决定了所有优化的方向
——见 [architecture.md](../docs/architecture.md)。

---

## 复现你的数据

```bash
python scripts/bench.py --rounds 5 --tokens 256
```

把输出贴到这里，方便对比不同硬件/配置。
