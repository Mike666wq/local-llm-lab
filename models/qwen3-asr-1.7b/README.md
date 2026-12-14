# Qwen3-ASR-1.7B 本机转写

在 Windows 上安装 uv、FFmpeg 和 curl.exe 后，在本目录执行以下命令。安装脚本仅处理 ASR，复用已有文件并按 ModelScope 官方清单验证 SHA-256。新环境使用 Python 3.13。当前机器的 runtime 复用了系统 Python 的 PyTorch 和 Transformers，单独安装了兼容的 Starlette 和 python-multipart。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\service.ps1 start
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\service.ps1 status
python .\verify.py
```

`start` 在后台运行，无开机自启。停止时运行 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\service.ps1 stop`。脚本检查 18081 监听进程的命令行，遇到其他服务会退出。可用环境变量 `ASR_BIND`（默认 `0.0.0.0`）和 `ASR_PORT`（默认 `18081`）调整监听地址和端口；托管调度时由 [mcp_llm](https://github.com/Mike666wq/mcp_llm) 将其设置为 `127.0.0.1:19081`。

仓库同级的 `Qwen3-ASR-1.7B` 保存 `weights`、`runtime`、`asr-*.log`、官方中英文录音和 `results/verification.json`。`verify.py` 检查健康状态、模型列表、中英文两段转写的关键词和无效输入的 HTTP 400（需要先有独立运行的 ASR 或管理器托管的 18081 入口）；首次测试需要联网获取缺少的录音。`verify_recording.py` 另测长录音、时间戳、字幕和两小时边界。

```powershell
curl.exe -F "file=@..\..\..\Qwen3-ASR-1.7B\asr_zh.wav" -F "model=qwen3-asr-1.7b" http://127.0.0.1:18081/v1/audio/transcriptions
```

默认直接监听 `0.0.0.0:18081`，所有可达 IPv4 接口均可访问，无来源限制、鉴权或 TLS。仅在可信网络使用。要改回本机模式，在启动前设置 `$env:ASR_BIND='127.0.0.1'`。`GET /health` 返回运行设备、繁忙状态和上传限制，`GET /v1/models` 返回模型名。模型使用官方 safetensors，CPU FP32，8 线程。`qwen3-asr-1.7b-6bit` 和 `whisper-1` 仅为兼容别名。

## 长录音和字幕

`POST /v1/audio/transcriptions` 使用 multipart 表单。`file` 为录音，`language` 留空自动识别，也可以传 `zh` 或 `en`。`prompt` 可提供术语提示。`response_format` 默认为 `json`，可选 `text`、`verbose_json`、`srt` 或 `vtt`。

```powershell
curl.exe -F "file=@meeting.m4a" -F "response_format=verbose_json" http://127.0.0.1:18081/v1/audio/transcriptions
```

每次最多 512 MiB、7200 秒。上传与解码临时文件在数据目录下，预留至少 1 GiB 可用磁盘。FFmpeg 解码为单声道 16 kHz PCM，按最长 30 秒窗口读取，优先在停顿处切分。低于约 −50 dBFS 的安静段可能被忽略，连续语音切分处也可能出现错漏。`verbose_json` 的 `segments` 中 `start` 和 `end` 是相对原录音起点的秒数，精度为片段级。没有逐字对齐或说话人分离。

接口同步返回，长录音需给客户端预留足够超时。一次只接受一个转写任务，忙时返回 429 和 `Retry-After`，超限返回 413。先运行 `python verify.py` 准备样本，再运行 `python verify_recording.py` 检查长录音、字幕及两小时静音边界，结果保存在 `results/recording.json`。

## 实测结果

2026-12-14 在本机（i9-13980HX / 32 GB RAM，CPU 8 线程，无 GPU 占用）的测试：

| 测试 | 结果 |
| --- | --- |
| 4.2 秒中文录音 | 转写正确，约 2.5～3.1 秒 |
| 15 秒英文录音 | 转写正确，约 8.8～11.8 秒 |
| 42 秒含长静音 M4A | 正确返回 2 个片段及时间范围 |
| 49 秒中英文混合 MP3 | 3 段英文重复与末尾中文均正确保留，约 26 秒 |
| WebM→SRT、MP3→VTT | 格式与时间轴正确 |
| 2 小时静音 FLAC | 正确忽略，返回空文本 |
| 超过 2 小时 | HTTP 413 |
| 无效音频 | HTTP 400 |
| 跨机（mint Open WebUI）访问 | 冷启动 15.7 秒，热请求约 3.9 秒 |

单次常驻内存约 9 GiB。两小时是格式与时长上限；连续两小时真实语音的识别质量和总耗时未实测。
