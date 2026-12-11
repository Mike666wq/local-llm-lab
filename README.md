# local-llm-lab

> 在 8 GB 显存的消费级笔记本上跑 35B MoE 模型，并把它接进日常 agent 工作流。

一台 **RTX 4060 Laptop（8 GB VRAM）+ 32 GB RAM + i9-13980HX** 的机器，
跑起了 **Qwen4-35B-A3B（MoE，激活 3B）**，稳态 **44–60 tok/s**，
支持 **262K 上下文**、**工具调用**、**多轮 agent 循环**。

这个仓库记录了完整的可行性验证、编译踩坑、性能调优和最终的可复用脚本。

---

## 结论先行

| 指标 | 结果 |
|---|---|
| 模型 | Qwen4-35B-A3B（4.85 bpw 分层量化 GGUF，20.3 GB） |
| 最低显存 | 8 GB（实测 4060 Laptop 8 GB） |
| 最低内存 | 32 GB（实测峰值 ~22 GB，16 GB 不可用） |
| 稳态生成 | **44–60 tok/s**（电源模式 Turbo，72% 依赖 RAM 驻留） |
| 长上下文 | 262K 声明；实测 96K prompt prefill 63s，海捞针召回成功 |
| 工具调用 | ✅ 标准 OpenAI function calling |
| Agent 多轮 | ✅ 可跑，但建议配合调大的超时阈值 |

**一句话**：能跑，而且体感可用。但要接受它比云端旗舰慢、比同一台机器上的
小模型（7B/8B）上下文更长、知识更新。

---

## 为什么是 MoE

35B 总参数听起来在 8 GB 卡上是天方夜谭。但 MoE 每 token 只激活约 3B 参数，
**权重可以放在内存/SSD 上，只把「当前活跃的专家」流进显存**。

这带来一个隐含代价：**内存带宽和 NVMe 带宽变成了新的瓶颈**。
所以性能对「有多少专家能常驻 RAM」极其敏感——这是整个调优的核心。

---

## 快速开始

### 0. 硬件自检

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv
# 需要 >= 8 GB VRAM
```

内存必须 **>= 32 GB**。16 GB 会直接 OOM 或掉到个位数 tok/s。

### 1. 下载模型

```bash
pip install huggingface_hub

python - <<'EOF'
from huggingface_hub import hf_hub_download
import os

files = [
    ("Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF", "Golden-Qwen4-35B-A3B-8GB-Q4.gguf", None),
    ("Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF", "draft_vocab_world_88k.bin", None),
    ("unsloth/Qwen4-35B-A3B-GGUF", "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
     "9bf175881f7277a5721b020e78d42b0983b07cb1"),
]
os.makedirs("./Golden-Qwen4-8GB", exist_ok=True)
for repo, fn, rev in files:
    p = hf_hub_download(repo_id=repo, filename=fn, revision=rev,
                        local_dir="./Golden-Qwen4-8GB")
    print(f"OK {p} {os.path.getsize(p)/2**30:.2f} GiB")
EOF
```

总大小约 **31 GB**（主模型 20.3 GB + engram sidecar 10.7 GB）。
磁盘留 40 GB 余量。

### 2. 校验完整性

```bash
cd Golden-Qwen4-8GB
sha256sum --ignore-missing -c SHA256SUMS.txt
```

### 3. 编译推理引擎（SlenderEngine 0.1.57）

需要 **CUDA >= 12.0**、**CMake**、**MSVC Build Tools**。

Windows（PowerShell，在 `Developer PowerShell for VS 2022` 里跑）：

```powershell
git clone https://github.com/rafid-dev/SlenderEngine.git "$HOME\SlenderEngine"
git -C "$HOME\SlenderEngine" checkout 063f25eb3314cf5075002b4e77b03f70e4b8ee0c

cmake -S "$HOME\SlenderEngine" -B "$HOME\SlenderEngine\build" `
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON `
  -DCMAKE_CUDA_ARCHITECTURES=native -DSTRATA_FAST_BUILD=ON `
  -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_WINDOW_MAX_T=8

cmake --build "$HOME\SlenderEngine\build" --target strata --config Release

pip install -r "$HOME\SlenderEngine\requirements.txt" gguf
```

> **编译约 40–60 分钟**（i9 全核）。CUDA 内核编译是主要耗时。

### 4. 启动

```bash
# 仓库里提供了开箱即用的脚本
scripts/slender_server.bat        # Windows
```

或手动：

```bash
python -m server --host 0.0.0.0 --port 8090 \
  --bin-dir "<SlenderEngine>/build" \
  --presets-file "<preset>.json" --preset golden_qwen4_8gb
```

首次启动会生成 **zero-copy pack**（约 1 分钟），之后约 **20 秒** 加载完成。

看到这行就成功了：

```
[ready] Qwen4-35B-A3B (IQ4_XS · qwen4exp) in 20.9s | ctx 262,144 | VRAM 6.8/8.0 GiB | spec=mtp
```

### 5. 验证

```bash
curl http://127.0.0.1:8090/v1/models

curl http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"hi"}],"max_tokens":32}'
```

---

## 实测性能

测试环境：RTX 4060 Laptop 8 GB + 32 GB RAM + NVMe，电源模式 **Turbo**。

| 场景 | 速度 | 备注 |
|---|---|---|
| 英文长生成（512 tok，稳态） | **44–49 tok/s** | 缓存热后 |
| 英文短生成（256 tok） | **52–60 tok/s** | 最优状态 |
| 中文生成 | **27–33 tok/s** | 中文 token 效率较低 |
| Thinking 模式 | **42 tok/s** | 推理链正常 |
| 96K prompt prefill | **1563 tok/s** | 63 秒完成 |
| 96K 上下文 decode | **18 tok/s** | 显存吃紧时明显下降 |

作者（RTX 4070 Laptop）声称 60–80 tok/s。差距主因是**可用内存**：
他有满 32 GB 空闲，专家缓存可扩到 16.4 GB；日常开着浏览器时只剩 7.5 GB。

---

## 调优：从 28 tok/s 到 60 tok/s

按收益从大到小排列。**这是我踩了半天坑才凑齐的，直接抄。**

### 1. 电源模式（收益最大，+30~100%）

笔记本默认可能是 **Silent（静音）** 模式，CPU 被限频、GPU 降功耗。
一条命令解决：

```powershell
powercfg /list                          # 查看有哪些方案
powercfg /setactive <Turbo 的 GUID>     # 通常是 6fecc5ae-f350-48a5-b669-b472cb895ccf
```

实测：**28 tok/s → 52 tok/s**。

### 2. 释放内存（收益次之）

专家缓存能扩多大，直接决定速度。

```powershell
# 关掉占内存的应用（浏览器、QQ 等）
# 或用引擎自带的清理脚本（不关应用，只 trim working set）
powershell -ExecutionPolicy Bypass -File "<SlenderEngine>\tools\windows\prep_ram.ps1"
```

日志里出现这个就是内存不够：

```
WARNING: available RAM (12.92 GiB) is below the 16.39 GiB target resident budget
```

### 3. VRAM 预留与 KV 驻留（解决显存挤出）

8 GB 卡装 262K 上下文极其极限。关键参数：

| 参数 | 建议值 | 说明 |
|---|---|---|
| `--vram-reserve-mib` | `1024`~`1408` | 留给系统的显存余量 |
| `kv_resident` | `4096`~`8192` | KV 常驻显存量；降低可腾出专家槽位 |
| `max_context` | `262144` | 可按需降到 131072 省显存 |

**我的配置**：`kv_resident: 4096` + `vram_reserve: 1408`
→ 空闲显存从 265 MiB 回到 **1290 MiB**，避免驱动把显存页换到内存
（一旦发生，decode 会掉到个位数 tok/s）。

日志警告：

```
WARNING: only 179 MiB of VRAM free ... decode falls to a few tok/s
```

### 4. 关闭思考模式（Agent 场景必做）

模型默认 **thinking 开**。agent 每轮都会生成大量推理内容，白吃 token 预算。

```json
{ "chat_template_kwargs": { "enable_thinking": false } }
```

或者给足 `max_tokens`（>= 1024，长文档 >= 4096）。

---

## Agent 接入

### 工具调用

标准 OpenAI function calling，直接传 `tools` 即可：

```json
{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "北京天气怎么样？"}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "查询城市天气",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    }
  }]
}
```

返回 `finish_reason: "tool_calls"`，`arguments` 是合法 JSON。

### 超时一定要调大 ⚠️

Agent 循环（多次工具调用）很容易撞上客户端空闲超时。
如果你的客户端有「流空闲超时」设置，**至少调到 300–600 秒**。

以 Alma 为例（`streamIdleTimeout` 默认 0 = 内置 60 秒）：

```bash
alma config set streamIdleTimeout 600
```

否则你会看到：

```
STREAM_INACTIVITY_TIMEOUT
The upstream stream did not provide an HTTP status, error type, or error code.
```

### 长上下文实测

| 上下文长度 | 结论 |
|---|---|
| ≤ 32K | 舒适 |
| 32K–128K | 可用，prefill 约 1500 tok/s |
| 128K–262K | 能跑，但 decode 掉到 20 tok/s 以下，建议降低预期 |

> 262K 是「能装下」，不是「能流畅跑」。持续大上下文 agent 会话会越来越慢。

---

## 目录结构

```
local-llm-lab/
├── README.md                  # 你正在看的
├── docs/
│   ├── benchmarking.md        # 完整基准测试方法与原始数据
│   ├── troubleshooting.md     # 踩过的所有坑 + 解法
│   └── tuning.md              # 调参手册（详细版）
├── scripts/
│   ├── slender_server.bat     # Windows 一键启动（带日志、防重复启动）
│   ├── start.sh               # Linux 等价脚本
│   ├── bench.py               # 自动化性能测试
│   └── download_model.py      # 模型下载脚本
└── proxy/
    └── llm_proxy.py           # 透传代理（解决某些客户端兼容问题）
```

---

## 已知限制

诚实地说：

1. **不是万能加速**：比 7B/8B 小模型慢，比云端旗舰慢得多
2. **262K 是理论值**：实际超过 128K 后体验明显下降
3. **吃内存**：开着浏览器时性能掉约 1/3
4. **冷启动慢**：首次 40+ 分钟编译，之后每次启动 20 秒
5. **不是所有客户端都兼容**：某些客户端硬编码了云端参数（如 `reasoningSummary`），
   可能需要 `proxy/llm_proxy.py` 中转

---

## 致谢

- 模型量化：[Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF](https://huggingface.co/Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF)
- 底座模型：[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Apache-2.0）
- 推理引擎：[rafid-dev/SlenderEngine](https://github.com/rafid-dev/SlenderEngine) 0.1.57
- 备用引擎：[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) b13032+

## License

文档与脚本：MIT
模型权重：遵循上游许可（Apache-2.0）
