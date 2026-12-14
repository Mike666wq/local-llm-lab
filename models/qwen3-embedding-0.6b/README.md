# Qwen3-Embedding-0.6B Q8_0

在 Windows x64 上从本目录运行以下命令。安装脚本使用 curl.exe 下载魔搭 Qwen 官方 GGUF 和 llama.cpp b13267 CPU 包，并核对两个文件的 SHA-256。验证需要 Python 3.12 或更新版本，仅使用标准库。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start.ps1
python .\verify.py
```

数据目录为仓库旁的 `Qwen3-Embedding-0.6B`。`weights` 保存权重，`runtime` 保存运行时，`logs` 保存启动日志，`results/verification.json` 保存最近一次通过的测试结果。

服务默认直接监听 `0.0.0.0:18082`，无来源限制和 API 密钥，所有可达 IPv4 接口均可访问。需要仅限本机时，在启动前设置 `$env:EMBEDDING_BIND='127.0.0.1'`。使用 CPU 4 线程、单槽、2048 token 上下文和 last-token pooling。启动时若端口已占用则退出。启动脚本返回后台进程 PID。运行 `./start.ps1 status` 查看监听地址，`./start.ps1 stop` 核对进程路径和权重后停止服务。

```powershell
$body = @{model='text-embedding-qwen3-embedding-0.6b'; input=@('北京','上海')} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:18082/v1/embeddings -Method Post -Body ([Text.Encoding]::UTF8.GetBytes($body)) -ContentType 'application/json'
```

验证脚本检查单条和批量结果、索引顺序、1024 维、单位范数、中文问答相似度排序及重复输入一致性。现有知识库切换前仍需对照旧服务验证检索效果。

## 实测结果

2026-12-14 在本机 CPU 4 线程的测试：

| 测试 | 结果 |
| --- | ---: |
| 单条文本 | 约 51 ms |
| 批量 3 条 | 约 97～101 ms |
| 批量 8 条 | 约 149 ms |
| 输出维度 | 1024 |
| 向量范数 | 1.00000001 |
| 相关句 / 无关句相似度 | 0.6288 / 0.2085 |
| 常驻内存 | 约 0.98 GiB |

本机使用的 `Qwen3-Embedding-0.6B-Q8_0.gguf`（639,150,592 字节）与原 `.203` 服务上报的文件大小和量化一致，但尚未逐向量比对原服务和知识库召回结果。托管调度时由 [mcp_llm](https://github.com/Mike666wq/mcp_llm) 启动在 `127.0.0.1:19082`，并继续以 `0.0.0.0:18082` 对外提供统一入口。
