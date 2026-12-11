# 调参手册

调参不是"把参数调大"，而是**在四份资源之间找平衡**。
读懂 [architecture.md](architecture.md) 之后再看本文会顺很多。

---

## 资源博弈图

```
        ┌─────────────────────────────────────────┐
        │  GPU 显存 8 GB                           │
        │  ├─ 固定层 ~4-5 GB（不可动）              │
        │  ├─ 专家缓存 ← 想要更多                  │
        │  ├─ KV 缓存   ← 想要更多（长上下文）       │
        │  └─ vram_reserve ← 系统安全垫            │
        └─────────────────────────────────────────┘
                    ↕ PCIe ~12 GB/s

        ┌─────────────────────────────────────────┐
        │  RAM 32 GB                              │
        │  ├─ 专家常驻 ← 想要更多（决定速度）        │
        │  ├─ 系统 + 应用                          │
        │  └─ ram_keep_gib                        │
        └─────────────────────────────────────────┘
                    ↕ NVMe ~5 GB/s

        ┌─────────────────────────────────────────┐
        │  NVMe：冷专家（越少越好）                  │
        └─────────────────────────────────────────┘
```

**核心事实**：GPU 利用率只有 17%。所以**所有调参都在优化数据流动，不是算力。**

---

## 收益排序（先做前面两项）

| 优化 | 收益 | 代价 |
|---|---:|---|
| ① 电源模式 Silent → Turbo | **+96%** | 无 |
| ② 释放内存（专家常驻 +77%） | **+77%** | 关应用 |
| ③ kv_resident 32768 → 4096 | +54% | 长上下文变慢 |
| ④ 加第二块 SSD | +17% | 花钱 |
| ⑤ 投机解码 spec 调整 | ±10% | 显存 |

**先做 ①②**，它们是纯收益，不牺牲任何东西。

---

## 一、系统层

### 1.1 电源模式（最重要，最容易被忽视）

笔记本默认可能是 Silent/节能，同时限制 CPU 频率和 GPU 功耗。

```powershell
powercfg /list
# GUID: 64a64f24-... (Silent) *     ← 带 * 的正在生效
# GUID: 6fecc5ae-... (Turbo)

powercfg /setactive 6fecc5ae-f350-48a5-b669-b472cb895ccf
```

**实测：28.2 → 52.0 tok/s。**

为什么影响这么大？因为 MoE 解码需要 CPU 线程参与
（专家调度、PCIe 拷贝、部分专家计算）。CPU 被限频到 2.2 GHz 时，
喂数据的速度就成了瓶颈。

### 1.2 内存释放（第二重要）

决定 RAM 常驻集能装多少专家。日志里的这个数字：

```
[engine] FileExpertSource: RAM budget 9.04 GiB:
         4253 of the 14.35 GiB of experts ...
```

`9.04` 越大越快。满内存时是 `16.39`。

| 手段 | 效果 |
|---|---|
| 关浏览器（Chrome/Edge） | +2–6 GiB |
| 关 QQ / 微信 / 云盘 | +1–2 GiB |
| `prep_ram.ps1`（引擎自带） | +0.1–1 GiB |
| 加内存到 64 GB | +32 GiB（终极方案） |

```powershell
# 引擎自带的轻量清理（trim working set，不关应用）
powershell -ExecutionPolicy Bypass -File "<SlenderEngine>\tools\windows\prep_ram.ps1"
```

### 1.3 页面文件

日志出现这个说明要撞提交限制：

```
WARNING the Windows commit limit is 45.6 GiB and 5.7 GiB of it is left
```

解法：系统属性 → 高级 → 虚拟内存 → 调大（或设为"系统管理"）。
或者降低 `max_context` 减少需求。

---

## 二、显存层

### 2.1 三个参数的相互关系

```
8 GB 显存
├─ 固定层（4–5 GB）       ← 不可调（attention/embedding/output）
├─ KV 缓存                ← max_context × kv_resident
├─ 专家缓存               ← 剩多少用多少
└─ vram_reserve           ← 安全垫
```

`kv_resident` 和"专家槽位"是**直接竞争**关系。

实测数据：

| kv_resident | 专家槽位 | 空闲显存 | decode |
|---:|---:|---:|---:|
| 32768 | 327 | 265 MiB | 28 tok/s ⚠️ |
| 16384 | 1310 | — | 43 tok/s |
| 8192 | 1560 | — | — |
| **4096** | **902** | **1290 MiB** | **55 tok/s** ✅ |

> 注意 4096 时槽位反而比 8192 少——因为还受 `vram_reserve` 影响。
> **这就是为什么必须实测，不能推算。**

### 2.2 显存健康度

```bash
nvidia-smi --query-gpu=memory.free --format=csv,noheader
```

| 空闲显存 | 判定 | 后果 |
|---|---|---|
| < 200 MiB | 🔴 危险 | 驱动把显存页换到内存，decode <10 tok/s |
| 200–500 MiB | 🟡 勉强 | 偶发卡顿 |
| 500–1200 MiB | 🟢 可用 | — |
| > 1200 MiB | 🟢 健康 | — |

引擎自己的阈值是 1024 MiB：

```
WARNING: only 179 MiB of VRAM free at the start of this request (below 1024 MiB)
```

### 2.3 推荐配置

```json
{
  "kv_resident": 4096,
  "max_context": 262144,
  "extra_args": ["--vram-reserve-mib", "1408"]
}
```

结果：`VRAM 6.8/8.0 GiB`，空闲 1290 MiB。

### 2.4 调节方法

**每次只改一项，重启后测速。**

```
起点：
  kv_resident = 4096
  vram_reserve = 1408
  max_context = 262144

步骤：
  1. 确认空闲显存 > 1000 MiB
  2. 逐步提高 kv_resident（×2），直到空闲显存降到 ~500 MiB
  3. 如果长上下文速度还是差，降 max_context
     （131072 是个好折中）
```

### 2.5 想要更长上下文怎么办

| 目标 | 配置 |
|---|---|
| 32K 舒适 | `kv_resident: 32768`, `max_context: 32768` |
| 128K 可用 | `kv_resident: 16384`, `max_context: 131072` |
| 262K 极限 | `kv_resident: 4096`, `max_context: 262144`（当前配置） |

**262K 是能装下，不代表流畅。** 实测 96K 时 decode 掉到 18 tok/s。

---

## 三、内存层

### 3.1 ram_keep_gib

```
RAM budget = 总内存 - 系统 - 应用 - ram_keep_gib
```

默认 4 GiB。降到 2 GiB 能多 2 GiB 专家预算，但系统会更紧张。

```json
{ "ram_keep_gib": 2.0 }
```

**只在内存确实吃紧、且你不需要跑别的东西时这样做。**

### 3.2 什么时候该考虑加内存

看到这个警告就是内存不够：

```
WARNING: available RAM (12.92 GiB) is below the 16.39 GiB target resident budget
```

32 → 64 GB 的收益：

| | 32 GB | 64 GB |
|---|---|---|
| 专家常驻 | 9–16 GiB | 16.39 GiB（全常驻） |
| decode | 31–55 tok/s | 稳定 55+ tok/s |

---

## 四、投机解码

`--spec N`（默认 4）控制 MTP 草稿深度。

```
原理：
  draft head 猜 N 个 token（轻量，不走完整 MoE）
  完整模型一次前向验证全部 N 个
  接受匹配的前缀
```

**对 MoE 特别划算**：验证 N 个 token 只需一次专家加载。

实测日志：

```
suffix drafts: 5 windows, 5 of 5 drafts accepted
```

命中的话，1 次专家加载换来多个 token。

| spec | 效果 |
|---:|---|
| 0 | 最慢，最省显存 |
| **4** | **默认，平衡最好** |
| 6–8 | 显存充裕时可试，不一定更快 |

显存吃紧时**不要提高** spec——draft head 也要占显存。

---

## 五、Agent 场景专项

### 5.1 必做：关思考模式

```json
{"chat_template_kwargs": {"enable_thinking": false}}
```

原因：思考内容会
1. 吃掉 `max_tokens` 预算 → 回答被截断
2. 增加下一轮 prompt 长度 → prefill 变慢
3. 累积上下文 → 更快撞 KV 上限

### 5.2 必做：调大客户端超时

本地 decode 慢，agent 一轮可能几十秒。客户端默认 60 秒很容易误杀。

```bash
# Alma 为例
alma config set streamIdleTimeout 600
```

其他客户端找 "idle timeout" / "stream timeout"，设 300–600 秒。

### 5.3 控制上下文增长

Agent 会话上下文不断累积，到 100K+ 后：
- prefill 变慢
- KV 压力大，专家槽位被挤

**做法**：定期开新会话 / 用客户端的上下文压缩 /
用 `--park ram` 让短请求不冲掉长会话的 KV。

---

## 六、诊断流程

速度不达预期，按这个顺序查：

```bash
# ① 电源模式（最常见）
powercfg /getactivescheme
# 必须是 Turbo/Performance

# ② 空闲显存
nvidia-smi --query-gpu=memory.free --format=csv
# 应 > 1000 MiB

# ③ 专家预算
grep "RAM budget" slender_srv.log | tail -1
# 越接近 16.39 GiB 越好

# ④ 有没有换页警告
grep "WARNING.*VRAM" slender_srv.log | tail -3

# ⑤ 实测
python scripts/bench.py --rounds 3 --tokens 256
```

### 速度参照表

| 状态 | decode |
|---|---|
| 显存换页中 | < 10 tok/s 🔴 |
| Silent + 内存紧张 | 15–28 |
| Turbo + 内存紧张 | 31–44 |
| Turbo + 内存充裕 | 52–60 |
| 作者（4070 + 全空内存） | 78–98 |

---

## 七、不要做的事

| ❌ 做法 | 为什么不行 |
|---|---|
| 调高 GPU 核心频率 | 瓶颈不是算力，GPU 只跑 17% |
| 加更强的 GPU 但内存不变 | 内存是瓶颈 |
| 提高 `spec` 到 8 | draft head 占显存，可能更慢 |
| 把 `kv_resident` 调到 32768 | 喘死专家缓存，28 tok/s |
| 用机械硬盘 | 带宽差一个数量级，方案失效 |
| 16 GB 内存跑这个模型 | 疯狂 swap，1–2 tok/s |

---

## 八、一键测速

```bash
python scripts/bench.py --rounds 5 --tokens 256
```

输出示例：

```
round   decode   prefill   tokens     wall
    1    52.0t    104.2t      256    4.24s
    2    56.6t    117.3t      256    4.57s
    3    59.3t    113.0t      256    4.37s
mean     56.0t    111.5t              4.39s
[OK] healthy
```
