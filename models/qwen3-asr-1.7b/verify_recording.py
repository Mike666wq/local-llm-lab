"""Run verify.py first to obtain the sample clips."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

DATA = Path(__file__).resolve().parents[3] / 'Qwen3-ASR-1.7B'
URL = 'http://127.0.0.1:18081/v1/audio/transcriptions'


def post(path, fmt, expected=200):
    raw = subprocess.check_output(['curl.exe', '-sS', '--noproxy', '*', '--max-time', '240',
                                   '-F', f'file=@{path}', '-F', f'response_format={fmt}',
                                   '-w', '\n%{http_code}', URL])
    body, status = raw.decode().rsplit('\n', 1)
    assert int(status) == expected, (status, body[:300])
    return body


def encode(path, *args):
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', *args, '-ar', '16000', '-ac', '1', str(path)], check=True)


with TemporaryDirectory(dir=DATA) as folder:
    root = Path(folder)
    source = str(DATA / 'asr_zh.wav')
    recording = root / 'meeting.m4a'
    encode(recording, '-i', source, '-i', source, '-filter_complex',
           '[0:a]apad=pad_dur=34[a];[a][1:a]concat=n=2:v=0:a=1', '-c:a', 'aac')
    info = json.loads(post(recording, 'verbose_json'))
    parts = info['segments']
    assert 42 < info['duration'] < 43 and len(parts) == 2, info
    assert parts[0]['start'] < 1 and parts[0]['end'] < 6 and parts[1]['start'] > 37, parts
    assert all(p['start'] < p['end'] <= info['duration'] and '交易' in p['text'] for p in parts), parts
    for ext, fmt, marker in [('webm', 'srt', '00:00:00,'), ('mp3', 'vtt', 'WEBVTT')]:
        path = root / ('sample.' + ext)
        encode(path, '-i', source)
        result = post(path, fmt)
        assert marker in result and ' --> ' in result and '交易' in result, result
    mixed = root / 'mixed.mp3'
    encode(mixed, '-stream_loop', '2', '-i', str(DATA / 'asr_en.wav'), '-i', source,
           '-filter_complex', '[0:a][1:a]concat=n=2:v=0:a=1')
    transcript = json.loads(post(mixed, 'verbose_json'))
    assert transcript['text'].lower().count('writing') == 3, transcript
    assert '交易' in transcript['segments'][-1]['text'], transcript
    assert all(a['end'] <= b['start'] for a, b in zip(transcript['segments'], transcript['segments'][1:]))
    silence = root / 'silent.flac'
    encode(silence, '-f', 'lavfi', '-i', 'anullsrc=r=16000:cl=mono', '-t', '7200')
    quiet = json.loads(post(silence, 'verbose_json'))
    assert quiet['duration'] == 7200 and not quiet['segments'] and not quiet['text'], quiet
    too_long = root / 'over.flac'
    encode(too_long, '-i', str(silence), '-af', 'apad=pad_dur=2')
    post(too_long, 'json', 413)
    post(recording, 'unknown', 400)
    report = dict(meeting=info, mixed=transcript, webm_srt=True, mp3_vtt=True, silence_seconds=quiet['duration'], over_limit=413)
    results = DATA / 'results'
    results.mkdir(exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (results / 'recording.json').write_text(text + '\n', encoding='utf-8')
    print(text)
