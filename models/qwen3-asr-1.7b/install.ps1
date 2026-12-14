$ErrorActionPreference = 'Stop'
$data = Join-Path (Resolve-Path "$PSScriptRoot\..\..\..").Path 'Qwen3-ASR-1.7B'
$python = Join-Path $data 'runtime\Scripts\python.exe'
Get-Command ffmpeg, uv, curl.exe | Out-Null
if (!(Test-Path $python)) {
    uv venv --python 3.13 "$data\runtime"
    if ($LASTEXITCODE) { throw 'Cannot create ASR environment' }
}
& $python -c "import torch, transformers, fastapi, uvicorn, numpy; assert torch.__version__.split('+')[0]=='2.14.0' and transformers.__version__=='5.16.1' and fastapi.__version__=='0.115.0'"
if ($LASTEXITCODE) {
    uv pip install --python $python torch==2.14.0 transformers==5.16.1 fastapi==0.115.0 uvicorn==0.30.0 numpy==2.5.3
    if ($LASTEXITCODE) { throw 'Cannot install ASR packages' }
}
uv pip install --python $python --no-deps starlette==0.38.6 python-multipart==0.0.34
if ($LASTEXITCODE) { throw 'Cannot install HTTP dependencies' }
& $python "$PSScriptRoot\download.py"
if ($LASTEXITCODE) { throw 'ASR checkpoint verification failed' }
