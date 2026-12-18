# 安装与启动

纯操作步骤。想理解**为什么**这样装，读 [architecture.md](architecture.md)。

---

## 0. 硬件检查

```bash
# GPU：需要 >= 8 GB VRAM
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

# 内存：需要 >= 32 GB
free -g                    # Linux
# Windows:
powershell -Command "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB"

# 磁盘：需要 >= 40 GB 空闲，且必须是 NVMe
df -h
```

**判断能否跑**：

```
(内存 GB + 显存 GB) / 模型大小 GB  >  1.2

(32 + 8) / 20.3 = 1.97   ✅ 充裕
(24 + 8) / 20.3 = 1.58   ✅ 可以
(16 + 8) / 20.3 = 1.18   ❌ 边缘，实测不可用
```

---

## 1. 下载模型（约 31 GB）

```bash
pip install huggingface_hub
python scripts/download_model.py --dir ./Golden-Qwen4-8GB
```

三个文件：

| 文件 | 大小 | 必需 |
|---|---|---|
| `Golden-Qwen4-35B-A3B-8GB-Q4.gguf` | 20.3 GiB | 主模型 |
| `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | 10.7 GiB | sidecar，缺了跑不了 |
| `draft_vocab_world_88k.bin` | 378 KiB | 投机解码用 |

### 校验

```bash
cd Golden-Qwen4-8GB
sha256sum --ignore-missing -c SHA256SUMS.txt
```

### 想用 Unsloth 量化（更快 8.5–11%）

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*" --local-dir ./models
```

启动时用 `--model <那个文件>` 覆盖。

---

## 2. 安装工具链

| 需要 | 版本 | 检查 |
|---|---|---|
| CUDA Toolkit | >= 12.0 | `nvcc --version` |
| CMake | >= 3.20 | `cmake --version` |
| MSVC (Win) | VS 2022 Build Tools | `cl` |
| GCC (Linux) | >= 11 | `gcc --version` |
| Python | >= 3.10 | `python --version` |

### Windows（winget 一把梭）

```powershell
winget install Kitware.CMake
winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
winget install Nvidia.CUDA
```

> **坑**：winget 装的 CMake 不在 `C:\Program Files\CMake`，
> 而在 `%LOCALAPPDATA%\Microsoft\WinGet\Packages\Kitware.CMake_*`。
> `where cmake` 找不到时去那里捞。

### Linux

```bash
sudo apt install -y build-essential cmake ninja-build python3-pip
# CUDA 按 NVIDIA 官方指引安装
```

---

## 3. 编译引擎（40–60 分钟）

```bash
git clone https://github.com/rafid-dev/SlenderEngine.git
cd SlenderEngine
git checkout 063f25eb3314cf5075002b4e77b03f70e4b8ee0c
```

### Windows（在 *Developer PowerShell for VS 2022* 里跑）

```powershell
$CUDA = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_CUDA=ON `
  -DCMAKE_CUDA_ARCHITECTURES=native `
  -DSTRATA_FAST_BUILD=ON `
  -DSTRATA_BUILD_SPLIT=OFF `
  -DSTRATA_BUILD_TESTS=OFF `
  -DSTRATA_WINDOW_MAX_T=8

cmake --build build --target strata --config Release
```

> `v13.5` 换成你的实际版本。
> 若报 `Failed to find nvcc`，显式设：
> `set CUDAToolkit_ROOT=$CUDA` 并把 `$CUDA\bin` 加进 `PATH`。

### Linux

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native \
  -DSTRATA_FAST_BUILD=ON -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_TESTS=OFF
cmake --build build --target strata -j$(nproc)
```

### Python 依赖

```bash
pip install -r requirements.txt gguf
```

> ⚠️ **别中途中断编译。** 单个 CUDA 内核可能编 10 分钟以上。
> 被外部超时杀掉后，用同样命令重跑会从断点继续（已完成的会跳过）。

### 验证

```bash
cd build
./slenderengine --version        # Linux
.\slenderengine.exe --version    # Windows
# 输出：slenderengine 0.1.57
```

---

## 4. 复制 CUDA DLL（Windows 必做）

CUDA 13.x 把运行时放在 `bin\x64\`，但引擎从 `bin\` 找：

```powershell
Copy-Item "$CUDA\bin\x64\*.dll" "<SlenderEngine>\build\"
```

**不做这步会报 `0xC0000135`，而且错误信息不会告诉你缺哪个 DLL。**

Linux 通常不需要（LD_LIBRARY_PATH 或 rpath 已处理）。

---

## 5. 启动

### 编辑脚本里的路径

```bat
rem scripts/slender_server.bat
set "MODEL_DIR=D:\LLM\Golden-Qwen4-8GB"
set "ENGINE_DIR=D:\LLM\Golden-Qwen4-8GB\SlenderEngine"
set "CUDA_DIR=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PRESET=%LOCALAPPDATA%\golden-qwen4-8gb\presets\golden_qwen4_8gb_port8090.json"
```

### 跑

```bash
scripts/slender_server.bat      # Windows 双击也行
scripts/start.sh                # Linux
```

**首次启动约 60 秒**（要建 zero-copy pack）。之后每次约 20 秒。

### 成功的标志

```
[ready] Qwen4-35B-A3B (IQ4_XS · qwen4exp) in 20.9s | ctx 262,144 | VRAM 6.8/8.0 GiB | spec=mtp
```

看到 `[ready]` 且 `VRAM x/8.0 GiB` 里空闲还有 1 GB 左右，就正常了。

---

## 6. 验证

```bash
# 状态
curl http://127.0.0.1:8090/v1/status

# 模型列表
curl http://127.0.0.1:8090/v1/models

# 一次推理
curl http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"hi"}],"max_tokens":32}'

# 完整测速（推荐）
python scripts/bench.py --rounds 3 --tokens 256
```

> **第一次请求会极慢**（14 tok/s 甚至更低），因为专家还在 SSD 上。
> 跑 2–3 次后才是稳态。`bench.py` 自带预热。

---

## 7. 首次使用必做的两项优化

不做这两项，你会误判"这方案不行"：

### ① 电源模式切 Turbo（+96%）

```powershell
powercfg /list
powercfg /setactive 6fecc5ae-f350-48a5-b669-b472cb895ccf
```

### ② 关掉吃内存的程序（+77%）

```powershell
powershell -ExecutionPolicy Bypass -File "<SlenderEngine>\tools\windows\prep_ram.ps1"
```

更有效的是手动关浏览器。

---

## 8. 局域网访问（可选）

脚本默认监听 `0.0.0.0`：

```bash
ipconfig | findstr IPv4          # Windows 查本机 IP
curl http://192.168.x.x:8090/v1/models
```

**连不上** = Windows 防火墙。管理员 PowerShell：

```powershell
netsh advfirewall firewall add rule name="SlenderEngine" dir=in action=allow protocol=TCP localport=8090
```

---

## 9. 停止

```bash
# Windows
taskkill /F /IM slenderengine.exe
taskkill /F /IM python.exe

# Linux
pkill -f "python -m server"
```

或者直接关终端窗口。

> ⚠️ 只杀 `slenderengine.exe` 不够，Python 服务进程还占着端口，
> 下次启动会撞端口。

---

---

## 附：语音与向量模型

Qwen3-ASR-1.7B 和 Qwen3-Embedding-0.6B 不占用显卡，按模型目录中的说明单独安装即可，不需要 CUDA 或 SlenderEngine：

```powershell
Set-Location D:\LLM\local-llm-lab

# 语音转写：Python 3.13、FFmpeg、uv、curl.exe
powershell -NoProfile -ExecutionPolicy Bypass -File .\models\qwen3-asr-1.7b\install.ps1
python .\models\qwen3-asr-1.7b\verify.py

# 文本向量：llama.cpp CPU，安装脚本自带 SHA-256 校验
powershell -NoProfile -ExecutionPolicy Bypass -File .\models\qwen3-embedding-0.6b\install.ps1
python .\models\qwen3-embedding-0.6b\verify.py
```

权重、runtime 和日志分别落在仓库旁的 `Qwen3-ASR-1.7B\`、`Qwen3-Embedding-0.6B\` 数据目录，不会进入 Git。如果打算用 [mcp_llm](https://github.com/Mike666wq/mcp_llm) 统一按需调度，安装完成后**不要**长期运行独立服务，交由管理器监听 18081/18082/18083 并在请求时启动 19081/19082/19083 上的推理进程。Reranker 的独立部署、运行参数与 Open WebUI `/v1/rerank` 接入见 `models/bge-reranker-base/README.md`。

| 模型 | 常驻内存 | 说明 |
| --- | ---: | --- |
| Qwen3-ASR-1.7B | 约 9 GiB | CPU FP32；单次最长 2 小时、512 MiB |
| Qwen3-Embedding-0.6B | 约 1 GiB | CPU 4 线程，Q8_0，2048 上下文 |

两者可以同时运行，但都不要和 Golden Qwen4 同时加载：32 GB 内存无法容纳 Golden 与任一辅助模型的组合。

## 下一步

- 装不上 / 起不来 → [troubleshooting.md](troubleshooting.md)
- 跑起来了但慢 → [tuning.md](tuning.md)
- 想懂原理 → [architecture.md](architecture.md)
