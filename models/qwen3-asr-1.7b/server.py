from collections import Counter
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from starlette.concurrency import run_in_threadpool
from starlette.formparsers import MultiPartException, MultiPartParser
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
from transformers.models.qwen3_asr.processing_qwen3_asr import _parse_single_output, resolve_language

from audio import MAX_BYTES, MAX_SECONDS, RATE, chunks, decode, subtitles

DATA = Path(__file__).resolve().parents[3] / 'Qwen3-ASR-1.7B'
WEIGHTS = DATA / 'weights'
MODEL = 'qwen3-asr-1.7b'
ALIASES = (MODEL, MODEL + '-6bit', 'whisper-1')
app = FastAPI()
lock = Lock()
torch.set_num_threads(8)
processor = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
# ModelScope's original checkpoint predates the native Transformers module names.
from transformers import Qwen3ASRConfig

config = Qwen3ASRConfig(audio_config={'output_dim': 2048})
engine, loading = Qwen3ASRForConditionalGeneration.from_pretrained(
    WEIGHTS, config=config, local_files_only=True, dtype=torch.float32,
    output_loading_info=True, key_mapping={
        r'^thinker.audio_tower.proj1.': 'model.multi_modal_projector.linear_1.',
        r'^thinker.audio_tower.proj2.': 'model.multi_modal_projector.linear_2.',
        r'^thinker.audio_tower.': 'model.audio_tower.',
        r'^thinker.model.': 'model.language_model.',
        r'^thinker.lm_head.': 'lm_head.',
    })
for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
    if loading.get(key):
        raise RuntimeError(f'{key}: {str(loading[key])[:300]}')
engine.eval()


@app.get('/health')
def health():
    return {'status': 'ok', 'model': MODEL, 'device': 'cpu', 'dtype': 'float32',
            'busy': lock.locked(), 'max_bytes': MAX_BYTES, 'max_seconds': MAX_SECONDS}


@app.get('/v1/models')
def models():
    return {'object': 'list', 'data': [{'id': MODEL, 'object': 'model', 'owned_by': 'Qwen'}]}


@torch.inference_mode()
def recognize(samples, language, prompt):
    messages = [{'role': 'system', 'content': prompt},
                {'role': 'user', 'content': [{'type': 'audio'}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if language:
        text += f'language {language}<asr_text>'
    inputs = processor(text=[text], audio=[samples], audio_kwargs={'pad_to_multiple_of': RATE}, return_tensors='pt')
    tokens = engine.generate(**inputs, max_new_tokens=1024, do_sample=False)
    generated = tokens[0, inputs.input_ids.shape[1]:]
    eos = engine.generation_config.eos_token_id
    if len(generated) == 1024 and generated[-1].item() not in (eos if isinstance(eos, list) else [eos]):
        raise HTTPException(422, 'Generation limit reached, transcription incomplete')
    return _parse_single_output(processor.decode(generated, skip_special_tokens=True))


def convert(source, form):
    if form.get('model', MODEL).lower() not in ALIASES:
        raise HTTPException(404, 'Unknown model')
    fmt = form.get('response_format', 'json')
    if fmt not in ('json', 'text', 'verbose_json', 'srt', 'vtt'):
        raise HTTPException(400, 'Unsupported response_format')
    lang = form.get('language', '').strip()
    try:
        language = resolve_language(lang) if lang.lower() not in ('', 'auto') else None
    except ValueError:
        raise HTTPException(400, 'Invalid language')
    pcm = source.with_suffix('.pcm')
    total = decode(source, pcm)
    segments = []
    languages = Counter()
    for start, end, samples in chunks(pcm, total):
        result = recognize(samples, language, form.get('prompt', ''))
        text = result['transcription'].strip()
        if text:
            detected = language or result['language'] or 'unknown'
            languages[detected] += end - start
            segments.append(dict(id=len(segments), start=start / RATE, end=end / RATE,
                                 text=text, language=detected))
    if fmt in ('srt', 'vtt'):
        mime = 'text/vtt' if fmt == 'vtt' else 'application/x-subrip; charset=utf-8'
        return PlainTextResponse(subtitles(segments, fmt), media_type=mime)
    text = '\n'.join(part['text'] for part in segments)
    if fmt == 'text':
        return PlainTextResponse(text)
    if fmt == 'json':
        return {'text': text}
    return dict(task='transcribe', language=language or max(languages, key=languages.get, default='unknown'),
                duration=total / RATE, text=text, segments=segments, timestamp_granularity='segment')


class UploadParser(MultiPartParser):
    # Starlette 0.38.6 queues writes asynchronously. Give FFmpeg a seekable file.
    complete = False
    size = 0

    def __init__(self, request, target):
        self.target = target
        super().__init__(request.headers, self.limited_body(request), max_files=1, max_fields=16)

    async def limited_body(self, request):
        received = 0
        async for block in request.stream():
            received += len(block)
            if received > MAX_BYTES + 65536:
                raise HTTPException(413, 'Request too large')
            yield block
            if received - self.size > 65536:
                raise HTTPException(413, 'Multipart metadata too large')

    def on_headers_finished(self):
        super().on_headers_finished()
        upload = self._current_part.file
        if upload:
            upload.file.close()
            if self._current_part.field_name != 'file':
                raise MultiPartException('Expected file field')
            upload.file = self.target

    def on_part_data(self, data, start, end):
        if self._current_part.file:
            self.size += end - start
            if self.size > MAX_BYTES:
                raise HTTPException(413, 'Maximum file size is 512 MiB')
        elif len(self._current_part.data) + end - start > 8192:
            raise MultiPartException('Form field too large')
        super().on_part_data(data, start, end)

    def on_end(self):
        self.complete = True


@app.post('/v1/audio/transcriptions')
async def transcribe(request: Request):
    if not lock.acquire(blocking=False):
        raise HTTPException(429, 'ASR busy', headers={'Retry-After': '30'})
    try:
        if request.headers.get('content-type', '').split(';')[0].lower() != 'multipart/form-data':
            raise HTTPException(400, 'Expected multipart/form-data')
        with TemporaryDirectory(dir=DATA, prefix='request-') as directory:
            source = Path(directory) / 'upload'
            with source.open('w+b') as target:
                parser = UploadParser(request, target)
                try:
                    form = await parser.parse()
                except (MultiPartException, ValueError) as exc:
                    raise HTTPException(400, 'Invalid multipart data') from exc
                if not parser.complete or not parser.size:
                    raise HTTPException(400, 'Missing or empty audio')
            return await run_in_threadpool(convert, source, form)
    finally:
        lock.release()


if __name__ == '__main__':
    uvicorn.run(app, host=os.getenv('ASR_BIND') or '0.0.0.0', port=int(os.getenv('ASR_PORT', '18081')))
