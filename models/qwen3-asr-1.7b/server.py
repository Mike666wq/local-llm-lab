from pathlib import Path
import subprocess
from threading import Lock

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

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
    return {'status': 'ok', 'model': MODEL, 'device': 'cpu', 'dtype': 'float32'}


@app.get('/v1/models')
def models():
    return {'object': 'list', 'data': [{'id': MODEL, 'object': 'model', 'owned_by': 'Qwen'}]}


@torch.inference_mode()
def recognize(samples, language, prompt):
    messages = [{'role': 'system', 'content': prompt},
                {'role': 'user', 'content': [{'type': 'audio'}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if language and language != 'auto':
        lang = {'zh': 'Chinese', 'en': 'English', 'ja': 'Japanese', 'yue': 'Cantonese'}.get(language, language)
        if not lang.isalpha():
            raise HTTPException(400, 'Invalid language')
        text += f'language {lang}<asr_text>'
    inputs = processor(text=[text], audio=[samples], audio_kwargs={'pad_to_multiple_of': 16000}, return_tensors='pt')
    tokens = engine.generate(**inputs, max_new_tokens=512, do_sample=False)
    output = processor.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return processor.extract_transcription(output)


@app.post('/v1/audio/transcriptions')
def transcribe(file: UploadFile, model: str = Form(MODEL), language: str = Form(''),
               prompt: str = Form(''), response_format: str = Form('json')):
    if model.lower() not in ALIASES:
        raise HTTPException(404, 'Unknown model')
    if response_format not in ('json', 'text'):
        raise HTTPException(400, 'Use json or text')
    data = file.file.read(25 * 1024**2 + 1)
    if len(data) > 25 * 1024**2:
        raise HTTPException(413, 'Maximum upload size is 25 MiB')
    try:
        pcm = subprocess.run(['ffmpeg', '-v', 'error', '-protocol_whitelist', 'pipe',
                              '-i', 'pipe:0', '-t', '31', '-ac', '1', '-ar', '16000',
                              '-f', 'f32le', 'pipe:1'], input=data, capture_output=True,
                             check=True, timeout=20).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        raise HTTPException(400, 'Cannot decode audio')
    samples = np.frombuffer(pcm, dtype='<f4').copy()
    if not samples.size or samples.size > 30 * 16000:
        raise HTTPException(400, 'Provide a nonempty clip up to 30 seconds')
    with lock:
        text = recognize(samples, language, prompt)
    return PlainTextResponse(text) if response_format == 'text' else {'text': text}


if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=18081)
