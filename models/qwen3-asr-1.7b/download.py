"""Download and verify the official ASR checkpoint from ModelScope."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[3]
CURL = ['curl.exe', '-fsSL', '--retry', '4', '--connect-timeout', '15', '--speed-limit', '1024', '--speed-time', '45']


def download(item):
    model, info = item
    name = info['Path']
    folder = ROOT / model / 'weights'
    target = (folder / name).resolve()
    if not target.is_relative_to(folder):
        raise ValueError(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + '.part')
    source = target if target.exists() else part
    if not source.exists() or source.stat().st_size != info['Size']:
        url = f'https://modelscope.cn/models/Qwen/{model}/resolve/master/{quote(name)}'
        subprocess.run(CURL + ['-C', '-', '-o', str(part), url], check=True)
        source = part
    with source.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != info['Sha256']:
            raise ValueError(f'Checksum mismatch for {source}')
    if source == part:
        part.replace(target)
    print('Verified', target, target.stat().st_size, flush=True)


if __name__ == '__main__':
    model = 'Qwen3-ASR-1.7B'
    url = f'https://modelscope.cn/api/v1/models/Qwen/{model}/repo/files?Revision=master&Recursive=true'
    files = json.loads(subprocess.check_output(CURL + [url]))['Data']['Files']
    jobs = [(model, f) for f in files if f['Type'] == 'blob' and f['Path'].endswith(('.json', '.safetensors', '.txt'))]
    if not any(f['Path'].endswith('.safetensors') for _, f in jobs):
        raise ValueError('Missing model shards')
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(download, sorted(jobs, key=lambda job: -job[1]['Size'])))
