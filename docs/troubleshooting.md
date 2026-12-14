# 踩坑记录

这份文档记录把 Qwen4-35B-A3B 跑起来过程中遇到的**每一个坑**。
按"问题出在哪一层"分组，方便定位。

> 先读 [architecture.md](architecture.md) 会让你更容易判断
> 某个现象是模型层、引擎层还是系统层的问题。

## 故障分层

| 层 | 典型症状 | 优先检查 |
|---|---|---|
| **模型层** | 输出质量差、乱码 token | 量化文件完整吗、校验和 |
| **引擎层** | 启动崩溃、DLL 缺失、编译失败 | CUDA/CMake/MSVC、DLL 路径 |
| **系统层** | 速度慢、卡顿、OOM | 电源模式、内存、显存余量 |
| **客户端层** | 超时、空响应、参数不认 | 超时阈值、API 兼容性 |

---

## 语音与向量模型

| 现象 | 优先检查 |
| --- | --- |
| `install.ps1` 报校验失败 | 删除 `weights` 下对应的 `.part` 和文件后重试；确认能访问 ModelScope 和 GitHub |
| ASR 起不来，日志有 `Router.__init__() got an unexpected keyword argument 'on_startup'` | Starlette 与 FastAPI 版本不匹配；重新运行 `install.ps1` 安装固定版本 |
| 18081 / 18082 端口被占用 | 是否还有独立服务或 mcp_llm 管理器在运行；同一端口只能有一个入口 |
| 转写结果少了开头或结尾的一句 | 切分窗口内重复语句或语言切换可能被合并；短语音建议整段提交，长录音注意停顿长度 |
| 长录音请求超时 | 服务同步返回，客户端超时需覆盖切换和所有分片；2 小时音频不是 2 小时等待 |
| `/health` 返回 `status: ok` 但 `loaded: false` | 正常：入口常驻，收到推理请求才加载 |
| 向量维度或召回与原知识库不同 | 先用原服务逐向量比对；不要直接混用新旧索引 |
| 两个模型同时加载后系统卡顿 | 检查是否误与 Golden 同时运行；三者不要同时驻留 |


## 1. 引擎启动即崩：`0xC0000135` (STATUS_DLL_NOT_FOUND)

**现象**

服务器日志里：

```
[error] engine failed to start: Engine exited unexpectedly (code=3221225781)
RuntimeError: Engine exited unexpectedly (code=3221225781)
```

`3221225781` = `0xC0000135` = DLL 找不到。

**原因**

CUDA 13.x 把运行时 DLL 放在了 `<CUDA>/bin/x64/` 子目录，
而引擎从 `PATH` 里找 `<CUDA>/bin/`，找不到 `cublas64_13.dll`。

验证方法：

```bash
objdump -p slenderengine.exe | grep "DLL Name"
# 会看到 cublas64_13.dll 等
```

**解法**

把 DLL 复制到引擎 exe 同目录（Windows 优先从 exe 所在目录加载）：

```bash
cp "$CUDA/bin/x64/"*.dll <SlenderEngine>/build/
```

或把 `<CUDA>/bin/x64` 加进 `PATH`。

---

## 2. 编译失败：`Failed to find nvcc`

**现象**

```
CMake Error at .../CMakeCUDAFindToolkit.cmake:104 (message):
  Failed to find nvcc.
  Compiler requires the CUDA toolkit. Please set the CUDAToolkit_ROOT variable.
```

**原因**

CMake 找不到 CUDA Toolkit，即使已经装了。

**解法**

构建脚本里显式设置：

```bat
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%
set CUDAToolkit_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5
```

> 注意：`v13.5` 会随你装的版本变化，先 `dir "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"` 确认。

---

## 3. 编译中途被杀：后台 shell 超时

**现象**

编译跑到 25% 或 63% 就中断，日志戛然而止，没有错误信息。

**原因**

如果通过某些工具/终端跑编译，它们对单条命令有 5–10 分钟超时，
而 CUDA 内核编译单项就可能超过这个时间。

**解法**

**用 Windows 原生分离进程**，不要依赖调用方的生命周期：

```vbscript
' run_build.vbs
CreateObject("Wscript.Shell").Run "cmd /c D:\LLM\resume_build.bat", 0, False
```

```powershell
cscript //nologo run_build.vbs
```

或者直接双击 `.bat`。编译脚本内部自己 `echo BUILD_EXIT=%ERRORLEVEL%`。

---

## 4. `.bat` 里的诡异报错：`'ost' 不是内部或外部命令`

**现象**

批处理文件里明明写的是 `echo [OK] ...`，却报 `'ost' 不是内部或外部命令`。

**原因**

`%errorlevel%` 在 `( )` 块内会在**解析时**展开，而不是运行时。
配合 `if ... (` 块会导致命令结构被破坏。

**错误写法**

```bat
if %errorlevel%==0 (
    echo [OK] 服务已运行     rem ← 这里的方括号和变量展开会出问题
    exit /b 0
)
```

**正确写法**

用 `goto` 跳出块：

```bat
curl -s --max-time 3 http://127.0.0.1:8090/v1/status >nul 2>&1
if not errorlevel 1 goto :already

:already
echo [OK] Service is already running
exit /b
```

另外：`rem` 后面紧跟 `---` 也可能被解析成命令，避免用 `rem ---`。

---

## 5. 双击 bat 一闪就没了

**现象**

双击启动脚本，黑窗口闪一下就关闭，看不出任何信息。

**原因（两个叠加）**

1. 端口 8090 已被别的进程占用 → Python 启动即退出
2. 窗口在脚本结束后自动关闭，来不及看错误

**解法**

1. 启动前先探测端口和已有服务
2. 结束时 `pause` 保留窗口
3. 或者按下面的「诊断端口占用」

---

## 6. 端口 8080 被 VMware 占用

**现象**

```
ERROR: [Errno 10048] error while attempting to bind on address ('127.0.0.1', 8080)
```

查 `netstat -ano | grep 8080` 发现是被 `vmnat.exe`（VMware NAT 服务）占了。

**解法**

换端口，或者关掉 VMware 虚拟网络。我最后用 **8090**。

诊断命令：

```bash
netstat -ano | grep ":8090.*LISTENING"
# 拿到 PID 后
tasklist /FI "PID eq <pid>"
```

---

## 7. 服务「已在运行」但 API 无响应

**现象**

端口在 `LISTENING`，但 `curl /v1/models` 一直挂起或超时。

**原因**

很可能是**残留的僵尸进程**：之前启动的 Python 服务没被杀干净，
占着端口但没有正常工作。

**解法**

```bash
# 找出占用者
netstat -ano | grep ":8090.*LISTENING"

# 强制杀掉（注意要连引擎子进程一起）
taskkill /F /PID <pid>
taskkill /F /IM slenderengine.exe
```

> ⚠️ 只杀 `slenderengine.exe` 不够——Python 服务进程还在，端口不会释放。

---

## 8. 速度只有 28 tok/s（远低于预期）

**现象**

作者说 60–80 tok/s，实际只有 28。

**原因（按可能性排序）**

1. **电源模式是 Silent/节能**：CPU 限频、GPU 降功耗 ← 最常见
2. **内存不足**：专家缓存被压缩，大量专家从 SSD 流式读取
3. **显存挤出**：驱动把显存页换到系统内存，decode 掉到个位数

**排查**

```powershell
powercfg /getactivescheme        # 看当前电源方案
nvidia-smi --query-gpu=memory.free --format=csv
```

看引擎日志里的关键行：

```
[engine] FileExpertSource: RAM budget 7.42 GiB: 3315 of the 14.76 GiB of experts ...
WARNING: available RAM (12.92 GiB) is below the 16.39 GiB target resident budget
```

`RAM budget` 越小越慢。满内存时能到 16.39 GiB。

**解法**

见 README 的「调优」章节。核心三步：
电源模式 Turbo → 释放内存 → 调整 `kv_resident` / `vram_reserve`。

---

## 9. 中文请求返回编码错误

**现象**

```
{"error":{"message":"'utf-8' codec can't decode byte 0xc4 in position 63: invalid continuation byte"}}
```

**原因**

Windows 命令行（cmd/Git Bash）默认代码页不是 UTF-8，
`curl -d '{"content":"中文"}'` 里的中文被按 GBK 编码发出去了。

**解法**

写成文件再 `--data-binary`：

```bash
python -c "import json;open('req.json','w',encoding='utf-8').write(json.dumps({...},ensure_ascii=False))"
curl --data-binary "@req.json" -H "Content-Type: application/json; charset=utf-8" http://...
```

---

## 10. Git Bash 的 `/tmp` 陷阱

**现象**

`curl -o /tmp/out.json` 之后，Python 读 `/tmp/out.json` 报文件不存在。

**原因**

Git Bash 的 `/tmp` 被映射到别处（如 `%USERPROFILE%\.config\...`），
而 Windows 下的 Python 看到的是真实的 `C:\tmp`。

**解法**

用 **Windows 绝对路径**，如 `D:/LLM/out.json`。
或者 `cygpath -w /tmp` 看它到底映射到哪。

---

## 11. 客户端报 `LLM_EMPTY_STREAM` / `STREAM_INACTIVITY_TIMEOUT`

**现象**

Agent 跑到一半：

```
STREAM_INACTIVITY_TIMEOUT
The upstream stream did not provide an HTTP status, error type, or error code.
```

或

```
LLM returned empty response after multiple retries
```

**原因**

客户端有「流空闲超时」看门狗。以 Alma 为例，默认基础值 **60 秒**，
按场景放大（cron ×5、imageGen ×3、reasoning ×4）。
Agent 跑了几十个工具后，单轮前摇很容易超过 60 秒。

**解法**

把超时调大。Alma：

```bash
alma config set streamIdleTimeout 600
```

其他客户端：找「idle timeout」「stream timeout」之类的设置，调到 300–600 秒。

> **注意**：这个报错跟模型无关。先确认截图/日志里的 provider 是本地还是云端，
> 别被同名模型搞混（云端路由也可能叫 `qwen4-35b-a3b`）。

---

## 12. 客户端不兼容：硬编码的 `reasoningSummary`

**现象**

某些客户端（如 Alma）走 OpenAI Responses API 时，
会给所有模型强行加上 `reasoningSummary` 参数，本地引擎不认，流直接空。

日志：

```
Warning: AI SDK: The feature "reasoningSummary" is not supported.
reasoningSummary is not supported for non-reasoning models
```

**解法**

仓库里的 `proxy/llm_proxy.py` 是一个**纯透传代理**，
把 `127.0.0.1:8091` 转发到 `127.0.0.1:8090`，
给客户端一个干净的兼容端点，同时记录所有请求便于排查。

```bash
python proxy/llm_proxy.py
# 然后把客户端的 baseURL 指向 http://127.0.0.1:8091/v1
```

---

## 13. 日志文件乱码（UTF-16）

**现象**

用记事本打开 `slender_srv.log` 显示一堆方块或乱码。

**原因**

PowerShell 的 `Tee-Object` 默认写 UTF-16LE。

**解法**

```powershell
Get-Content slender_srv.log |
  Set-Content slender_srv_utf8.log -Encoding utf8
```

或者启动时用 `Out-File -Encoding utf8`。

---

## 快速自检清单

启动失败时按顺序过一遍：

```bash
# 1. GPU 在吗
nvidia-smi

# 2. 显存够吗
nvidia-smi --query-gpu=memory.free --format=csv

# 3. 内存够吗（要 >= 32 GB 总量）
powershell -Command "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB"

# 4. 端口被占了吗
netstat -ano | grep ":8090.*LISTENING"

# 5. 引擎文件在吗
ls <SlenderEngine>/build/slenderengine.exe

# 6. 能独立运行引擎吗
cd <SlenderEngine>/build && ./slenderengine.exe --version
# 应该输出 slenderengine 0.1.57

# 7. 服务健康吗
curl http://127.0.0.1:8090/v1/status
```
