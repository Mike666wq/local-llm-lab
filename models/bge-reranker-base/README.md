# bge-reranker-base 本机中文重排

独立目录、按需加载的轻量神经重排服务，兼容 Open WebUI External Reranker 的 `POST /v1/rerank`。

- 模型：`BAAI/bge-reranker-base`（XLM-RoBERTa sequence classification，MIT）。权重来自公开镜像，运行时 `local_files_only=True`、`trust_remote_code=False`，不执行远程代码。
- 默认只监听 `127.0.0.1:18083`，空闲自动卸载；也可由 [mcp_llm](https://github.com/Mike666wq/mcp_llm) 托管为按需辅助模型（后端仅监听 `127.0.0.1:19083`）。
- 数据目录与仓库平级：`D:\LLM\bge-reranker-base\` 保存 `weights\`、`runtime\`、`logs\`，均不提交 Git。

## 接口

`POST /v1/rerank`（也接受 `/rerank`）

```json
{"model": "bge-reranker-base", "query": "问题", "documents": ["片段1", "片段2"], "top_n": 2}
```

返回：

```json
{"model": "bge-reranker-base", "results": [{"index": 0, "relevance_score": 0.98}], "usage": {"total_tokens": 123}}
```

- `documents` 支持字符串或含 `text`/`content`/`document` 的对象；`relevance_score` 为 sigmoid 归一化分数（0–1）。
- `GET /health`、`GET /v1/models` 查询状态与模型名，不加载权重。
- `POST /load`、`POST /unload` 为管理器/运维控制接口（与推理共用访问校验与密钥）：显式加载或卸载权重；卸载后释放显存并保留轻量进程以加速下次加载，空闲策略仍由调度器控制。
- 限制：最多 128 文档、2 MB 请求体、512 token 截断、batch 16。

## 安装与运行

1. 准备权重（约 1.1 GiB）：

   ```powershell
   $env:HF_ENDPOINT = 'https://hf-mirror.com'
   python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-base', local_dir='D:/LLM/bge-reranker-base/weights', allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','sentencepiece.bpe.model','special_tokens_map.json'])"
   ```

2. 独立 venv 安装 `torch`（CUDA）、`transformers`、`sentencepiece`、`safetensors`、`fastapi`、`uvicorn`；或者在不修改共享依赖的前提下，通过 venv 的 `.pth` 只读引用已有兼容 GPU 运行环境。
3. 启动/测试：

   ```powershell
   D:\LLM\bge-reranker-base\runtime\Scripts\python.exe D:\LLM\bge-reranker-base\server.py
   D:\LLM\bge-reranker-base\runtime\Scripts\python.exe -B D:\LLM\bge-reranker-base\test_rerank.py
   ```

`test_rerank.py` 仅使用合成中文网络与单片机问答，检查 Top-1 相关性、延迟、格式与鉴权失败分支。

## 配置

| 环境变量 | 默认 | 说明 |
| --- | --- | --- |
| `RERANK_HOST` / `RERANK_PORT` | `127.0.0.1` / `18083` | 默认回环；非回环必须同时设置 `RERANK_ALLOW_NON_LOOPBACK=1`、`RERANK_ALLOWED_CLIENTS` 与 API 密钥 |
| `RERANK_API_KEY` / `RERANK_API_KEY_FILE` | 空 | Bearer 密钥或密钥文件路径（常量时间比较）；不写入日志 |
| `RERANK_ALLOWED_CLIENTS` | 空 | 允许访问的非回环客户端 IP/CIDR 列表（逗号或换行分隔）；回环始终允许 |
| `RERANK_IDLE_SECONDS` | `300` | 空闲卸载秒数；`0` 关闭进程内卸载（由外部调度器卸载进程时使用） |
| `RERANK_GPU_MEMORY_FRACTION` | `0.30` | 进程显存比例上限 |
| `RERANK_DTYPE` | `auto` | GPU 默认 `float16`，CPU 默认 `float32` |
| `RERANK_BATCH_SIZE` / `RERANK_MAX_TOKENS` | `16` / `512` | 批量与截断长度 |
| `RERANK_MAX_DOCS` | `128` | 单次请求最大文档数 |

## 安全

- 默认不对外网/局域网开放；非回环访问要求来源 IP 在允许列表内且携带独立 Bearer 密钥。
- 仅允许指定主机访问、密钥不入库、不回显；日志不记录查询或文档正文。
- 与 `mcp_llm` 托管联用时，由管理入口执行来源 IP 与密钥校验并转发到 `127.0.0.1:19083`；后端进程不直接对外监听。
