# 调参手册

在 8 GB 显存上跑 35B MoE，本质是**四份资源之间的零和博弈**：

```
     ┌──────────────┐
     │  GPU 显存     │  8 GB：模型热层 + KV 缓存 + 专家缓存
     │  8 GB        │
     └──────────────┘
     ┌──────────────┐
     │  系统内存     │  32 GB：专家常驻 + 页面缓存 + 系统
     │  32 GB       │
     └──────────────┘
     ┌──────────────┐
     │  NVMe 带宽    │  ~12 GB/s：冷专家流式读取
     └──────────────┘
     ┌──────────────┐
     │  CPU        │  参与 prefill 的专家计算
     └──────────────┘
```

每一份涨，另一份就少。调参就是找平衡点。

---

## 参数总览

| 参数 | 作用 | 默认 | 我的值 | 影响 |
|---|---|---|---|---|
| `--vram-reserve-mib` | 留给系统的显存 | 1024 | **1408** | ↑ 更稳，↓ 更多专家槽位 |
| `kv_resident` | KV 常驻显存的 cell 数 | 32768 | **4096** | ↓ 腾显存给专家 |
| `max_context` | 最大上下文 | 262144 | 262144 | ↓ 省显存和内存 |
| `ram_keep_gib` | 保留多少内存不用于专家 | 4 | 4 | ↓ 多装专家 |
| `--park` | 会话缓存策略 | ram | ram | 短请求不冲掉长 KV |
| `--spec` | 投机解码深度 | 4 | 4 | ↑ 更快但更吃显存 |
| `expert_cache` | 专家缓存策略 | auto | auto | 一般不用动 |

---

## 一、电源与系统层

### 电源模式（收益最大）

笔记本的「静音/节能」模式会同时限制 CPU 频率和 GPU 功耗。
这一项能带来 **30–100%** 的提升。

```powershell
powercfg /list
# 现有电源使用方案
# GUID: 27fa6203-... (Performance)
# GUID: 381b4224-... (平衡)
# GUID: 64a64f24-... (Silent) *        ← 如果带 * 就是当前生效
# GUID: 6fecc5ae-... (Turbo)

powercfg /setactive 6fecc5ae-f350-48a5-b669-b472cb895ccf
```

实测：28 tok/s → **52 tok/s**。

### 内存清理

引擎自带一个不关应用的清理脚本：

```powershell
powershell -ExecutionPolicy Bypass -File "<SlenderEngine>\tools\windows\prep_ram.ps1"
```

它只 trim 各进程的 working set，不会关闭任何程序。
实测能回收 0.1–1 GB。

**更有效的做法**：启动前手动关掉浏览器。
Chrome/Edge 每个标签都吃几百 MB，对专家缓存影响很大。

### 页面文件

Windows 提交限制 = 物理内存 + 页面文件。
如果日志出现：

```
WARNING the Windows commit limit is 45.6 GiB and 5.7 GiB of it is left
```

说明快撞限制，需要**调大页面文件**（系统属性 → 高级 → 虚拟内存），
或降低 `max_context`。

---

## 二、显存分配

### 理解三者的关系

```
8 GB 显存
├── 模型固定层（attention/embedding 等，约 4–5 GB）
├── KV 缓存（kv_resident 控制，nvfp4 压缩）
├── 专家缓存（自动填充剩余空间）
└── vram_reserve（留给系统的安全垫）
```

`kv_resident` 每降低一档，就能多塞几十到几百个专家槽位。

日志里能看到实际数量：

```
cache=902_slots    # kv_resident=4096 时
cache=1310_slots   # kv_resident=16384 时
cache=1560_slots   # kv_resident=8192 + reserve=1408 时
```

**但槽位多不等于快**——如果显存被榨到只剩 100 MB，驱动会开始把显存页换到内存，
decode 直接掉到个位数。

### 判断显存是否健康

```bash
nvidia-smi --query-gpu=memory.used,memory.free --format=csv
```

| 空闲显存 | 状态 |
|---|---|
| < 200 MiB | ⚠️ 危险，会发生换页 |
| 200–500 MiB | 勉强 |
| 500–1200 MiB | 可用 |
| > 1200 MiB | 健康 |

引擎日志的警告阈值是 1024 MiB：

```
WARNING: only 179 MiB of VRAM free at the start of this request (below 1024 MiB)
```

### 推荐配置

```json
{
  "kv_resident": 4096,
  "max_context": 262144,
  "extra_args": ["--vram-reserve-mib", "1408"]
}
```

结果：VRAM 6.8/8.0 GiB，空闲 **1290 MiB**，健康。

调节顺序（每次只改一项，重启后测速）：

1. 先保证空闲显存 > 1000 MiB
2. 再逐步提高 `kv_resident`（每次 ×2），直到空闲显存降到 500 MiB 左右
3. 如果觉得长上下文速度差，再考虑降 `max_context`

---

## 三、内存分配

### 专家常驻预算

引擎日志：

```
[engine] FileExpertSource: RAM budget 7.42 GiB: 3315 of the 14.76 GiB of experts ...
```

- `14.76 GiB` = 所有不在显存的专家总量
- `7.42 GiB` = 实际能放进内存的部分
- 剩下的（7.3 GiB）每次都要从 NVMe 读

**这直接决定速度**。满 16.39 GiB 常驻时能到作者的 60–80 tok/s。

### 怎么提高预算

```
可用 RAM = 总内存 - 系统占用 - 其他应用 - ram_keep_gib
```

三个方向：

1. **关应用**（最有效）
2. **降 `ram_keep_gib`**：从 4 降到 2，能多 2 GiB 预算（但系统会更紧张）
3. **加内存**：32 → 64 GB 是终极方案

### 32 GB 是硬下限

作者明确说 16 GB 不支持。实测峰值：

```
Peak PSS: 20.7–22.5 GiB
+ Swap:   1.4–2.6 GiB
```

16 GB 机器会疯狂 swap，速度掉到 1–2 tok/s。

---

## 四、投机解码

`--spec N` 控制 MTP（Multi-Token Prediction）投机解码的深度。
原理：用轻量 draft head 先猜 N 个 token，再一次性验证。

| 值 | 效果 |
|---|---|
| 0 | 关闭（最慢但最省显存） |
| 4 | 默认，平衡 |
| 8 | 更快但更吃显存，可能反而变慢 |

**实测**：默认 4 已经不错。如果你显存宽裕（>1.5 GB 空闲）可以试 6 或 8。
显存吃紧时保持 4。

---

## 五、Agent 场景优化

### 必做：关思考

```json
{"chat_template_kwargs": {"enable_thinking": false}}
```

思考模式会生成大量推理内容。在 agent 多轮循环里，这些内容会：
1. 吃掉 `max_tokens` 预算 → 回答被截断
2. 增加下一轮的 prompt 长度 → prefill 变慢
3. 累积上下文 → 更快撞到 KV 上限

### 必做：调大客户端超时

本地模型 decode 慢，agent 一轮可能要几十秒。
客户端默认的空闲超时（常为 60 秒）很容易误杀。

```bash
# Alma
alma config set streamIdleTimeout 600
```

### 建议：控制上下文增长

Agent 会话的上下文会不断累积。到 100K+ 后：
- prefill 越来越慢（虽然有大缓存加速）
- KV 缓存压力大，专家槽位被挤

**做法**：
- 定期开新会话
- 或用客户端的「上下文压缩」功能
- 或用 `--park ram` 让短请求不冲掉长会话的 KV 缓存

---

## 六、性能诊断流程

速度不达预期时，按这个顺序查：

```bash
# ① 电源模式？
powercfg /getactivescheme
# 必须是 Turbo/Performance，不能是 Silent

# ② 空闲显存？
nvidia-smi --query-gpu=memory.free --format=csv
# 应该 > 1000 MiB

# ③ 专家预算？
grep "RAM budget" slender_srv.log | tail -1
# 越接近 16.39 GiB 越好

# ④ 有没有显存换页警告？
grep "WARNING.*VRAM" slender_srv.log | tail -3

# ⑤ 实测速度
curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"write 200 words about the sea"}],"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}' \
  | python -c "import json,sys; d=json.load(sys.stdin); print(d['timings'])"
```

响应里的 `timings` 字段：

```json
{
  "prompt_n": 34,
  "prompt_per_second": 104.2,
  "predicted_n": 256,
  "predicted_per_second": 55.4      ← 这就是 decode 速度
}
```

### 正常值参考

| 状态 | predicted_per_second |
|---|---|
| 电源 Silent + 内存紧张 | 15–28 |
| 电源 Turbo + 内存紧张 | 44–52 |
| 电源 Turbo + 内存充裕 | 52–60 |
| 显存换页中 | < 10 ⚠️ |

---

## 七、快速测速脚本

```bash
python scripts/bench.py --url http://127.0.0.1:8090 --rounds 3
```

会输出每轮 decode 速度、prompt 速度，以及平均值。
