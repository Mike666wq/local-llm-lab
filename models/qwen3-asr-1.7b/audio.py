from pathlib import Path
import subprocess

import numpy as np
from fastapi import HTTPException

RATE = 16000
FRAME = RATE // 50
WINDOW = 30 * RATE
MAX_SECONDS = 7200
MAX_BYTES = 512 * 1024**2


def decode(source: Path, pcm: Path):
    limit = MAX_SECONDS * RATE * 2
    # Allow an extra second so a clipped decode can never pass the size check.
    args = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-protocol_whitelist', 'file',
            '-format_whitelist', 'mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mp3,wav,flac,ogg,aac',
            '-i', str(source), '-map', '0:a:0', '-ac', '1', '-ar', str(RATE),
            '-fs', str(limit + 2 * RATE), '-f', 's16le', str(pcm)]
    try:
        result = subprocess.run(args, stderr=subprocess.DEVNULL, timeout=600)
    except subprocess.TimeoutExpired:
        raise HTTPException(408, 'Audio decoding timed out')
    size = pcm.stat().st_size if pcm.exists() else 0
    if size > limit:
        raise HTTPException(413, 'Maximum duration is 7200 seconds')
    if result.returncode or not size:
        raise HTTPException(400, 'Cannot decode audio')
    return size // 2


def chunks(path, total):
    # 20 ms frames. Preserve sample offsets even when whole windows are silent.
    offset = 0
    with path.open('rb') as stream:
        while offset < total:
            stream.seek(offset * 2)
            samples = np.frombuffer(stream.read(WINDOW * 2), '<i2').astype(np.float32) / 32768
            power = np.pad(samples ** 2, (0, -len(samples) % FRAME)).reshape(-1, FRAME).mean(axis=1)
            active = power > 1e-5  # -50 dBFS
            edges = np.flatnonzero(np.diff(np.r_[True, active, True])).reshape(-1, 2)
            cut = len(samples)
            for left, right in edges:
                # Separate utterances before repeated phrases or a change of language
                # can be collapsed by decoding. Keep brief pauses within one utterance.
                if right - left >= 30:  # 600 ms, including leading silence
                    cut = min(cut, (left + right) // 2 * FRAME)
                    if left == 0:
                        cut = min(len(samples), (right - 10) * FRAME)
                    break
            else:
                if offset + cut < total:
                    pauses = [(a + b) // 2 for a, b in edges if b - a >= 10 and a + b >= 2000]
                    if pauses:
                        cut = pauses[-1] * FRAME
                    else:
                        # Continuous speech: choose a low-energy boundary in the last 2 s.
                        cut = (1400 + int(power[1400:].argmin())) * FRAME
            voiced = np.flatnonzero(active[:(cut + FRAME - 1) // FRAME])
            if voiced.size:
                start = max(0, (int(voiced[0]) - 10) * FRAME)
                end = min(cut, (int(voiced[-1]) + 11) * FRAME)
                yield offset + start, offset + end, samples[start:end]
            offset += cut


def subtitles(segments, fmt):
    def stamp(seconds):
        minutes, ms = divmod(round(seconds * 1000), 60000)
        hours, minutes = divmod(minutes, 60)
        seconds, ms = divmod(ms, 1000)
        sep = ',' if fmt == 'srt' else '.'
        return f'{hours:02}:{minutes:02}:{seconds:02}{sep}{ms:03}'

    lines = ['WEBVTT', ''] if fmt == 'vtt' else []
    for part in segments:
        if fmt == 'srt':
            lines.append(str(part['id'] + 1))
        lines.extend([f"{stamp(part['start'])} --> {stamp(part['end'])}",
                      ' '.join(part['text'].splitlines()), ''])
    return '\n'.join(lines) + ('\n' if lines else '')
