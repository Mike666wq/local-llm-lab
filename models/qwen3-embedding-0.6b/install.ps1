$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath("$PSScriptRoot\..\..\..\Qwen3-Embedding-0.6B")
New-Item -ItemType Directory -Force -Path "$root\weights", "$root\runtime" | Out-Null
function Get-VerifiedFile($url, $path, $sha) {
    if (Test-Path $path) {
        if ((Get-FileHash $path).Hash -ne $sha) { throw "Unexpected checksum for $path" }
        return
    }
    $tmp = "$path.$PID.part"
    curl.exe -fLsS --retry 3 -o $tmp $url
    if ($LASTEXITCODE -ne 0 -or (Get-FileHash $tmp).Hash -ne $sha) { throw "Download failed verification: $tmp" }
    Move-Item $tmp $path
}
$name = 'Qwen3-Embedding-0.6B-Q8_0.gguf'
Get-VerifiedFile "https://modelscope.cn/models/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/master/$name" "$root\weights\$name" '06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439'
$zip = "$root\runtime\llama-b13267-bin-win-cpu-x64.zip"
Get-VerifiedFile 'https://github.com/ggml-org/llama.cpp/releases/download/b13267/llama-b13267-bin-win-cpu-x64.zip' $zip 'd1ece60cfb215e689e3e75bbfafd9e12f32a063d293e1a8b319710325bc30d01'
$dest = "$root\runtime\b13267"
if (!(Test-Path "$dest\llama-server.exe")) { Expand-Archive -LiteralPath $zip -DestinationPath $dest }
& "$dest\llama-server.exe" --version
exit $LASTEXITCODE
