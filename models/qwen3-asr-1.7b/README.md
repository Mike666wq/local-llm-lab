# Qwen3-ASR-1.7B 本机转写

在 Windows 上安装 uv、FFmpeg 和 curl.exe 后，在本目录执行以下命令。安装脚本仅处理 ASR，复用已有文件并按 ModelScope 官方清单验证 SHA-256。新环境使用 Python 3.13。当前机器的 runtime 复用了系统 Python 的 PyTorch 和 Transformers，单独安装了兼容的 Starlette 和 python-multipart。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\service.ps1 start
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\service.ps1 status
python .\verify.py
```

`start` 在后台运行，无开机自启。停止时运行 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\service.ps1 stop`。脚本检查 18081 监听进程的命令行，遇到其他服务会退出。

仓库同级的 `Qwen3-ASR-1.7B` 保存 `weights`、`runtime`、`asr-*.log`、官方中英文录音和 `results/verification.json`。测试检查健康状态、模型列表、两段转写的关键词和无效输入的 HTTP 400。首次测试需要联网获取缺少的录音。

```powershell
curl.exe -F "file=@..\..\..\Qwen3-ASR-1.7B\asr_zh.wav" -F "model=qwen3-asr-1.7b" http://127.0.0.1:18081/v1/audio/transcriptions
```

服务只监听本机回环地址。`GET /health` 可查看运行设备，`GET /v1/models` 返回模型名。转写支持 `json` 或 `text`，可省略 `language` 自动识别。单次最多 25 MiB、30 秒，扩展名由 FFmpeg 自动识别。推理串行执行，使用 CPU FP32 和 8 个线程。`qwen3-asr-1.7b-6bit` 和 `whisper-1` 仅为客户端兼容别名。此服务使用官方 safetensors，未量化。长录音需先分段。
