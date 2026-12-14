import json
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen
import wave

DATA = Path(__file__).resolve().parents[3] / 'Qwen3-ASR-1.7B'
BASE = 'http://127.0.0.1:18081'
SOURCE = 'https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/'


def request(path, *fields):
    args = ['curl.exe', '-sS', '--max-time', '90', '-w', '\n%{http_code}']
    for field in (f'file=@{path}', *fields):
        args.extend(['-F', field])
    raw = subprocess.check_output(args + [BASE + '/v1/audio/transcriptions'])
    body, code = raw.decode('utf-8').rsplit('\n', 1)
    return int(code), body


with urlopen(BASE + '/health', timeout=5) as response:
    report = {'health': json.load(response)}
with urlopen(BASE + '/v1/models', timeout=5) as response:
    assert json.load(response)['data'][0]['id'] == 'qwen3-asr-1.7b'
for lang, phrase in [('zh', '交易几乎停滞'), ('en', 'writing for other people')]:
    path = DATA / f'asr_{lang}.wav'
    if not path.exists():
        subprocess.run(['curl.exe', '-fsSL', '--max-time', '60', SOURCE + path.name, '-o', str(path)], check=True)
    with wave.open(str(path)) as audio:
        duration = audio.getnframes() / audio.getframerate()
    fields = ['model=qwen3-asr-1.7b-6bit'] if lang == 'zh' else ['language=en', 'response_format=text']
    start = time.perf_counter()
    status, body = request(path, *fields)
    elapsed = time.perf_counter() - start
    assert status == 200, (status, body)
    text = json.loads(body)['text'] if lang == 'zh' else body
    assert phrase in text.lower(), text
    report[lang] = dict(text=text, seconds=round(elapsed, 3), audio_seconds=round(duration, 3), rtf=round(elapsed / duration, 3))
report['invalid_audio'], _ = request(DATA / 'weights' / 'config.json')
assert report['invalid_audio'] == 400
output = json.dumps(report, ensure_ascii=False, indent=2)
(DATA / 'results').mkdir(exist_ok=True)
(DATA / 'results' / 'verification.json').write_text(output, encoding='utf-8')
print(output)
