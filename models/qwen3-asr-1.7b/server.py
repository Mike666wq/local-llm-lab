from collections import Counter
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from starlette.concurrency import run_in_threadpool
from starlette.formparsers import MultiPartException, MultiPartParser
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration, StoppingCriteria, StoppingCriteriaList
from transformers.models.qwen3_asr.processing_qwen3_asr import _parse_single_output, resolve_language

from adaptive import (
    EARLY_LOOKBACK_TOKENS,
    PRE_SPLIT_SECONDS,
    REQUEST_BUDGET_SECONDS,
    adaptive_max_new_tokens,
    early_repetition,
    is_degenerate_repetition,
    pre_split_window,
    should_presplit,
    transcribe_adaptive,
)
from audio import MAX_BYTES, MAX_SECONDS, RATE, chunks, decode, subtitles

DATA = Path(__file__).resolve().parents[3] / 'Qwen3-ASR-1.7B'
WEIGHTS = DATA / 'weights'
MODEL = 'qwen3-asr-1.7b'
ALIASES = (MODEL, MODEL + '-6bit', 'whisper-1')
app = FastAPI()
lock = Lock()

REQUESTED_DEVICE = (os.getenv('ASR_DEVICE') or 'cuda').strip().lower()
if REQUESTED_DEVICE in ('cuda', 'gpu'):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for ASR but torch.cuda.is_available() is false')
    DEVICE = torch.device('cuda')
    DTYPE = torch.bfloat16
    DTYPE_LABEL = 'bfloat16'
elif REQUESTED_DEVICE == 'cpu':
    torch.set_num_threads(8)
    DEVICE = torch.device('cpu')
    DTYPE = torch.float32
    DTYPE_LABEL = 'float32'
else:
    raise RuntimeError(f'Unsupported ASR_DEVICE: {REQUESTED_DEVICE}')

print(f'ASR startup: requested_device={REQUESTED_DEVICE} torch={torch.__version__} cuda_available={torch.cuda.is_available()}', flush=True)
processor = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
# ModelScope's original checkpoint predates the native Transformers module names.
from transformers import Qwen3ASRConfig

config = Qwen3ASRConfig(audio_config={'output_dim': 2048})
engine, loading = Qwen3ASRForConditionalGeneration.from_pretrained(
    WEIGHTS, config=config, local_files_only=True, dtype=DTYPE,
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
engine.to(DEVICE)
engine.eval()
actual_param = next(engine.parameters())
actual_device = actual_param.device
actual_dtype = str(actual_param.dtype).replace('torch.', '')
if REQUESTED_DEVICE in ('cuda', 'gpu') and actual_device.type != 'cuda':
    raise RuntimeError(f'ASR model failed to load on CUDA; actual device={actual_device}')
if REQUESTED_DEVICE == 'cpu' and actual_device.type != 'cpu':
    raise RuntimeError(f'ASR model loaded on unexpected device={actual_device}')
DEVICE_LABEL = actual_device.type
DTYPE_LABEL = actual_dtype
print(f'ASR model loaded on {actual_device} with dtype {actual_dtype} (requested={REQUESTED_DEVICE})', flush=True)


@app.get('/health')
def health():
    return {'status': 'ok', 'model': MODEL, 'device': DEVICE_LABEL, 'dtype': DTYPE_LABEL,
            'busy': lock.locked(), 'max_bytes': MAX_BYTES, 'max_seconds': MAX_SECONDS}


@app.get('/v1/models')
def models():
    return {'object': 'list', 'data': [{'id': MODEL, 'object': 'model', 'owned_by': 'Qwen'}]}


class _EarlyRepetitionStopping(StoppingCriteria):
    def __init__(self, prompt_length):
        self.prompt_length = prompt_length
        self.triggered = False
        self.token_count = 0

    def __call__(self, input_ids, scores, **kwargs):
        batch = input_ids.shape[0]
        gen_len = input_ids.shape[1] - self.prompt_length
        if gen_len < 8:
            return torch.zeros(batch, dtype=torch.bool, device=input_ids.device)
        start = max(self.prompt_length, input_ids.shape[1] - EARLY_LOOKBACK_TOKENS)
        tail = input_ids[0, start:].tolist()
        if early_repetition(tail):
            self.triggered = True
            self.token_count = gen_len
            return torch.ones(batch, dtype=torch.bool, device=input_ids.device)
        return torch.zeros(batch, dtype=torch.bool, device=input_ids.device)


@torch.inference_mode()
def _generate_window(samples, language, prompt, hard=False):
    messages = [{'role': 'system', 'content': prompt},
                {'role': 'user', 'content': [{'type': 'audio'}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if language:
        text += f'language {language}<asr_text>'
    inputs = processor(text=[text], audio=[samples], audio_kwargs={'pad_to_multiple_of': RATE}, return_tensors='pt')
    inputs = inputs.to(DEVICE)
    max_new_tokens = adaptive_max_new_tokens(len(samples), hard=hard)
    stopper = _EarlyRepetitionStopping(inputs.input_ids.shape[1])
    stopping_criteria = StoppingCriteriaList([stopper])
    gen_kwargs = {
        'max_new_tokens': max_new_tokens,
        'do_sample': False,
        'stopping_criteria': stopping_criteria,
    }
    if hard:
        gen_kwargs['repetition_penalty'] = 1.15
    if DEVICE.type == 'cuda':
        for key in list(inputs.keys()):
            value = inputs[key]
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                inputs[key] = value.to(device=DEVICE, dtype=DTYPE)
        with torch.autocast(device_type='cuda', dtype=DTYPE):
            tokens = engine.generate(**inputs, **gen_kwargs)
    else:
        tokens = engine.generate(**inputs, **gen_kwargs)
    generated = tokens[0, inputs.input_ids.shape[1]:]
    token_count = len(generated)
    if stopper.triggered:
        return None, 'repetition', stopper.token_count or token_count
    eos = engine.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    if len(generated) >= max_new_tokens and generated[-1].item() not in eos_ids:
        return None, 'limit', token_count
    pad = getattr(engine.generation_config, 'pad_token_id', None)
    analysis = [int(token) for token in generated.tolist()]
    while analysis and (analysis[-1] in eos_ids or (pad is not None and analysis[-1] == pad)):
        analysis.pop()
    if is_degenerate_repetition(analysis):
        return None, 'repetition', token_count
    return _parse_single_output(processor.decode(generated, skip_special_tokens=True)), None, token_count


def recognize(samples, language, prompt):
    result, reason, _tokens = _generate_window(samples, language, prompt)
    if reason == 'limit':
        raise HTTPException(422, 'Generation limit reached, transcription incomplete')
    if reason == 'repetition':
        raise HTTPException(422, 'Degenerate transcription output (repetition)')
    return result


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
    request_started = time.monotonic()
    deadline = request_started + REQUEST_BUDGET_SECONDS
    stats = {'windows': 0, 'ok': 0, 'abnormal': 0, 'presplit': 0, 'skipped': 0}
    skipped_samples = 0
    state = {'limit_seen': False}
    status = 'ok'
    try:
        pcm = source.with_suffix('.pcm')
        total = decode(source, pcm)
        print(f'ASR request start: duration={total / RATE:.2f}s budget={REQUEST_BUDGET_SECONDS:.0f}s', flush=True)
        segments = []
        languages = Counter()
        prompt = form.get('prompt', '')

        def run_window(chunk, chunk_start, chunk_end, hard=False):
            t0 = time.monotonic()
            result, reason, token_count = _generate_window(chunk, language, prompt, hard=hard)
            elapsed = time.monotonic() - t0
            stats['windows'] += 1
            mode = ' hard' if hard else ''
            if reason is None:
                stats['ok'] += 1
                print(
                    f'ASR window ok{mode}: {chunk_start / RATE:.2f}-{chunk_end / RATE:.2f}s '
                    f'({len(chunk) / RATE:.2f}s) tokens={token_count} elapsed={elapsed:.2f}s',
                    flush=True,
                )
            else:
                stats['abnormal'] += 1
                if reason == 'limit':
                    state['limit_seen'] = True
                print(
                    f'ASR window abnormal{mode}: {chunk_start / RATE:.2f}-{chunk_end / RATE:.2f}s '
                    f'({len(chunk) / RATE:.2f}s) reason={reason} tokens={token_count} elapsed={elapsed:.2f}s',
                    flush=True,
                )
            return result, reason

        def on_skip(s, e, reason):
            nonlocal skipped_samples
            stats['skipped'] += 1
            skipped_samples += e - s
            print(
                f'ASR window skipped: {s / RATE:.2f}-{e / RATE:.2f}s ({(e - s) / RATE:.2f}s) reason={reason}',
                flush=True,
            )
            max_skip = max(int(30 * RATE), int(total * 0.25))
            if skipped_samples > max_skip:
                raise HTTPException(
                    422,
                    f'Too many degenerate repetition windows skipped ({skipped_samples / RATE:.2f}s)',
                )

        for start, end, samples in chunks(pcm, total):
            if should_presplit(state['limit_seen'], start, end):
                parts = pre_split_window(samples, start, end)
                stats['presplit'] += 1
                print(
                    f'ASR presplit: {start / RATE:.2f}-{end / RATE:.2f}s -> '
                    + ', '.join(f'{a / RATE:.2f}-{b / RATE:.2f}s' for a, b, _ in parts),
                    flush=True,
                )
            else:
                parts = [(start, end, samples)]
            for part_start, part_end, part_samples in parts:
                pieces = transcribe_adaptive(
                    part_samples,
                    part_start,
                    part_end,
                    run_window,
                    deadline=deadline,
                    allow_drop_repetition=True,
                    on_skip=on_skip,
                )
                for piece_start, piece_end, result in pieces:
                    text = result['transcription'].strip()
                    if text:
                        detected = language or result['language'] or 'unknown'
                        languages[detected] += piece_end - piece_start
                        segments.append(dict(id=len(segments), start=piece_start / RATE, end=piece_end / RATE,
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
    except HTTPException as exc:
        status = f'http_{exc.status_code}'
        raise
    except Exception as exc:
        status = type(exc).__name__
        raise
    finally:
        print(
            f'ASR request summary: status={status} elapsed={time.monotonic() - request_started:.2f}s '
            f'windows={stats["windows"]} ok={stats["ok"]} abnormal={stats["abnormal"]} '
            f'presplit={stats["presplit"]} skipped={stats["skipped"]}',
            flush=True,
        )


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
