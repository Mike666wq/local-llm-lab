# Agent 工作流调优指南

本文档记录 Golden Qwen4-35B-A3B 在 agent 自动化任务场景下的完整调优方案。
所有结论来自实测（10 场景压测 + 诊断实验），不是猜的。

---

## 压测结果总览

| 场景 | 结果 | 说明 |
|---|---|---|
| W1 多步规划 | ✅（修复后） | 需要 system prompt 引导 |
| W2 工具链（search→fetch） | ✅ | 原生支持 |
| W3 错误恢复 | ✅ | 不死循环，能换策略 |
| W4 长会话记忆 | ⚠️ | 20 轮后_recall 下降，见下文 |
| W5 并行子任务 | ✅ | 3 路并发正常 |
| W6 结构化 JSON | ✅ | schema 遵循良好 |
| W7 长上下文 needle | ✅ | 10K tokens 召回成功 |
| W8 高频工具调用 | ✅（修复后） | 需要 tool_choice=required |
| W9 复杂结果解析 | ✅ | 嵌套 JSON 正确提取 |
| W10 工具选择 | ✅ 4/5 | 1 个边界 case 失败 |

---

## 三层调优架构

```
┌─────────────────────────────────────────────────┐
│  客户端（Alma / 你的代码）                        │
│  → tool_choice, enable_thinking, max_tokens     │
│  → 每次请求时带上的参数                           │
├─────────────────────────────────────────────────┤
│  网关（magpie）                                  │
│  → 超时/耐心/连接复用/路由                        │
│  → 不能改请求内容，纯透传                         │
├─────────────────────────────────────────────────┤
│  引擎（SlenderEngine）                          │
│  → preset: system_prompt, sampling defaults     │
│  → 所有经过的请求自动注入                         │
└─────────────────────────────────────────────────┘
```

**关键认知：magpie 不能注入参数。** 它只管路由和超时。
模型行为调优必须在客户端或引擎侧做。

---

## 第一层：引擎 preset（已配置）

文件：`%LOCALAPPDATA%\golden-qwen4-8gb\presets\golden_qwen4_8gb_port8090.json`

```json
{
  "system_prompt": "You are a capable AI assistant. When tools are available, 
   use them by making tool calls — never write code or fabricate results in 
   your text response. For file operations, always use the provided file tools 
   (read_file, write_file, list_dir). Be concise and direct.",
  "sampling": { "max_tokens": 32768 }
}
```

**作用**：每个经过引擎的请求自动注入这段 system prompt，客户端不用管。
**生效条件**：修改后需重启引擎。

### 为什么这段 prompt 有效

实测发现：不给明确指令时，模型倾向于**把代码写在文本回复里**而不是调工具。
加了 "never write code in text, always use tools" 后，write_file 调用正确率从 0% 跳到 100%。

---

## 第二层：magpie 网关（已配置）

文件：mint 上 `/opt/magpie/data/magpie/providers.json`

```json
{
  "id": "asus-qwen4",
  "keepAlive": true,
  "maxConcurrency": 1
}
```

```json
{
  "id": "locl-qwen4",
  "members": ["asus-qwen4/Qwen4-35B-A3B"],
  "firstToken": 120,
  "patience": 300
}
```

| 参数 | 值 | 作用 |
|---|---|---|
| `keepAlive` | true | 复用 TCP 连接，省握手开销 |
| `firstToken` | 120s | 首 token 等待上限（本地模型冷启动慢） |
| `patience` | 300s | 整体请求耐心（默认 60s 太紧） |
| `maxConcurrency` | 1 | 本地引擎串行处理，排队而非并发 |

**注意**：`auto-qwen4-35b-a3b` 组的 members 是云节点（autodl），不包含本机。
要用本地模型，选 `group/locl-qwen4` 或直接 `asus-qwen4/Qwen4-35B-A3B`。

---

## 第三层：客户端参数（每次请求带）

这是**最关键的一层**，也是之前出问题最多的地方。

### 必带参数

```json
{
  "chat_template_kwargs": {
    "enable_thinking": false
  }
}
```

**为什么**：Qwen4 默认开启 thinking。在 agent 场景下：
- thinking 内容会吃掉 max_tokens 预算
- 增加下一轮 prompt 长度
- 累积上下文加速

关掉后 token 效率提升约 40%。

### 工具调用时必带

```json
{
  "tool_choice": "required"   // 当确定这轮必须用工具时
}
```

**为什么**：实测 `tool_choice: "auto"` 时，连续相同模式的调用到第 5 次开始"偷懒"
（用文本回复代替工具调用）。改成 `required` 后 10/10 成功。

**什么时候用 auto**：不确定是否需要工具时（比如用户可能只是闲聊）。
**什么时候用 required**：agent 工作流中明确需要工具步骤时。

### 推荐组合

```json
{
  "model": "Qwen4-35B-A3B",
  "messages": [...],
  "tools": [...],
  "tool_choice": "required",
  "max_tokens": 4096,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

---

## 已知限制与缓解

### 1. 长会话记忆衰减（W4）

**现象**：20 轮对话后，早期注入的事实只能 recalls 1/4。
**原因**：注意力稀释，不是引擎问题。
**缓解**：
- 定期开新会话
- 关键信息放 system prompt 而不是散落在对话里
- 用客户端的上下文压缩功能

### 2. 高频工具调用的"偷懒"（W8）

**现象**：连续 5+ 次相同模式调用后，模型开始用文本代替工具。
**原因**：量化模型在重复模式下的注意力退化。
**缓解**：
- `tool_choice: "required"`（最有效，10/10）
- 每次调用间变化 prompt 措辞
- 分批处理（每 10 次歇一下）

### 3. 短上下文过度推理

**现象**：2 轮对话时模型说"用户没提供信息"，12 轮时反而能正确回忆。
**原因**：thinking 残留行为（即使设了 enable_thinking=false，模型仍有推理倾向）。
**缓解**：system prompt 里明确"直接回答，不要质疑用户是否提供了信息"。

### 4. 工具选择边界 case（W10）

**现象**：5 个场景中 1 个选错工具（"Save this text to a file" 没调 write_file）。
**原因**：prompt 措辞模糊时模型犹豫。
**缓解**：system prompt 里列举常见映射（"create/save/write file → write_file"）。

---

## 压测脚本

两个脚本可用于回归测试：

| 脚本 | 覆盖 | 用法 |
|---|---|---|
| `agent_stress_test.py` | 基础 9 场景（短对话/流式/工具/并发等） | `python agent_stress_test.py` |
| `agent_workflow_stress.py` | 高级 10 场景（规划/链式/错误恢复/长会话等） | `python agent_workflow_stress.py` |

跑之前确保引擎在 8090 端口运行。

---

## 快速检查清单

部署 agent 前过一遍：

- [ ] 引擎 preset 里有 system_prompt（工具使用指令）
- [ ] magpie group 配了 firstToken >= 120, patience >= 300
- [ ] 客户端请求带 `enable_thinking: false`
- [ ] 工具调用步骤带 `tool_choice: "required"`
- [ ] 选对模型：`group/locl-qwen4`（本地）而不是 `auto/qwen4-35b-a3b`（云端）
- [ ] 跑一遍 `agent_stress_test.py` 确认全绿

---

## 重要发现：thinking 问题的真相（2026-12-12 补充）

### 现象
Agent 请求中 `content: null`，所有 token 都在 `reasoning_content` 里。

### 根因
**不是 thinking 没关掉，而是 max_tokens 太小。**

Qwen4 的 thinking 是模型内建行为。当 `max_tokens=32` 时：
- 模型开始 think → 预算用完了 → content 为空
- 客户端看到 `content: null`，以为 thinking 没关

当 `max_tokens=512` 时：
- 模型 think 12 chars → 直接回答 "391" → content 正常
- 总共只用 15 tokens

### 正确做法

| 场景 | max_tokens | enable_thinking |
|---|---|---|
| Agent 工具调用 | **>= 1024**（推荐 4096） | false（省 token） |
| 简单问答 | >= 256 | 随意 |
| 长文生成 | >= 8192 | 随意 |

**核心原则：max_tokens 必须给够，让模型有空间 think + answer。**

### 不需要做的事
- ~~注入 proxy~~ （过度工程）
- ~~改引擎源码~~ （回滚了）
- ~~magpie 配置~~ （它不管这个）
- ~~system prompt 关 thinking~~ （template 层面控制不了模型行为）

### 唯一需要做的事
确保客户端（Alma / agent framework）发请求时：
1. `max_tokens >= 1024`（agent 场景）
2. 可选带 `enable_thinking: false`（减少无效 think tokens）
3. 处理响应时**同时读 content 和 reasoning_content**，不要只看 content

