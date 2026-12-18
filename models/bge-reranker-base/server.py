"""Local neural reranker compatible with Open WebUI external /v1/rerank.

Model: BAAI/bge-reranker-base (XLM-RoBERTa sequence classification, MIT).
No remote code, no network access at runtime (local_files_only=True).
Binds to loopback by default and enforces an optional Bearer API key and
client-IP allowlist; non-loopback binding requires both.
"""
import gc
import hmac
import ipaddress
import json
import logging
import math
import os
import threading
import time
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv('RERANK_MODEL_DIR', str(ROOT / 'weights')))
MODEL_ID = os.getenv('RERANK_MODEL_ID', 'bge-reranker-base')
HOST = os.getenv('RERANK_HOST', '127.0.0.1')
PORT = int(os.getenv('RERANK_PORT', '18083'))
API_KEY_FILE = os.getenv('RERANK_API_KEY_FILE', '')
ALLOWED_CLIENTS = os.getenv('RERANK_ALLOWED_CLIENTS', '')
IDLE_SECONDS = int(os.getenv('RERANK_IDLE_SECONDS', '300'))
MAX_DOCS = int(os.getenv('RERANK_MAX_DOCS', '128'))
MAX_QUERY_CHARS = int(os.getenv('RERANK_MAX_QUERY_CHARS', '8000'))
MAX_DOC_CHARS = int(os.getenv('RERANK_MAX_DOC_CHARS', '32000'))
MAX_BODY_BYTES = int(os.getenv('RERANK_MAX_BODY_BYTES', str(2 * 1024 * 1024)))
BATCH_SIZE = int(os.getenv('RERANK_BATCH_SIZE', '16'))
MAX_TOKENS = int(os.getenv('RERANK_MAX_TOKENS', '512'))
GPU_MEMORY_FRACTION = float(os.getenv('RERANK_GPU_MEMORY_FRACTION', '0.30'))
ALLOW_NON_LOOPBACK = os.getenv('RERANK_ALLOW_NON_LOOPBACK', '0') == '1'
DTYPE_NAME = os.getenv('RERANK_DTYPE', 'auto').lower()

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger('reranker')

LOOPBACK_HOSTS = {'127.0.0.1', 'localhost', '::1'}


def _api_key():
    value = os.getenv('RERANK_API_KEY', '').strip()
    if value:
        return value
    if API_KEY_FILE:
        try:
            value = Path(API_KEY_FILE).read_text(encoding='ascii').strip()
        except OSError:
            return ''
    return value


def _allowed_networks():
    networks = []
    for item in ALLOWED_CLIENTS.replace('\n', ',').split(','):
        item = item.strip()
        if not item:
            continue
        try:
            networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            continue
    return networks


ALLOWED_NETWORKS = _allowed_networks()


def _peer_ip(request: Request):
    peer = request.client.host if request.client else ''
    try:
        return ipaddress.ip_address(peer)
    except ValueError:
        return None


def _validate_binding():
    if HOST in LOOPBACK_HOSTS:
        return
    if not ALLOW_NON_LOOPBACK or not _api_key():
        raise RuntimeError(
            'Refusing non-loopback bind without RERANK_ALLOW_NON_LOOPBACK=1 and an API key'
        )


def _check_access(request: Request):
    ip = _peer_ip(request)
    if ip is None:
        raise HTTPException(403, 'Forbidden client')
    loopback = ip.is_loopback
    if not loopback:
        if not ALLOW_NON_LOOPBACK or not any(ip in net for net in ALLOWED_NETWORKS):
            raise HTTPException(403, 'Client address is not allowed')
    key = _api_key()
    if key:
        header = request.headers.get('authorization', '')
        scheme, _, token = header.partition(' ')
        if scheme.lower() != 'bearer' or not hmac.compare_digest(token.strip(), key):
            raise HTTPException(401, 'Invalid or missing API key')
    elif not loopback:
        raise HTTPException(403, 'API key is required for non-loopback access')


def _select_dtype():
    if not torch.cuda.is_available():
        return torch.device('cpu'), torch.float32, 'float32'
    if DTYPE_NAME in ('bf16', 'bfloat16'):
        return torch.device('cuda'), torch.bfloat16, 'bfloat16'
    if DTYPE_NAME in ('fp32', 'float32'):
        return torch.device('cuda'), torch.float32, 'float32'
    return torch.device('cuda'), torch.float16, 'float16'


class ModelManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.tokenizer = None
        self.device = torch.device('cpu')
        self.dtype = torch.float32
        self.dtype_label = 'float32'
        self.last_used = 0.0
        self.load_count = 0
        self.unload_count = 0
        self.fraction_set = False
        self._stop = threading.Event()
        self._idle_thread = threading.Thread(target=self._idle_loop, name='idle-unload', daemon=True)
        self._idle_thread.start()

    def _set_fraction(self):
        if self.fraction_set or not torch.cuda.is_available():
            return
        if 0 < GPU_MEMORY_FRACTION < 1:
            torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)
        self.fraction_set = True

    def _load_locked(self):
        if self.model is not None:
            return
        self.device, self.dtype, self.dtype_label = _select_dtype()
        self._set_fraction()
        started = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_DIR), local_files_only=True, use_fast=True
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True,
            dtype=self.dtype,
            use_safetensors=True,
            trust_remote_code=False,
        )
        model.to(self.device)
        model.eval()
        self.tokenizer = tokenizer
        self.model = model
        self.load_count += 1
        self.last_used = time.monotonic()
        log.info(
            'model loaded: device=%s dtype=%s load_s=%.2f pid=%d',
            self.device, self.dtype_label, time.monotonic() - started, os.getpid(),
        )

    def _unload_locked(self):
        if self.model is None:
            return
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.unload_count += 1
        log.info('model unloaded (idle release) pid=%d', os.getpid())

    def _idle_loop(self):
        if IDLE_SECONDS <= 0:
            return
        while not self._stop.wait(5):
            if self.model is None:
                continue
            if time.monotonic() - self.last_used < IDLE_SECONDS:
                continue
            if self.lock.acquire(blocking=False):
                try:
                    if self.model is not None and time.monotonic() - self.last_used >= IDLE_SECONDS:
                        self._unload_locked()
                finally:
                    self.lock.release()

    def status(self):
        return {
            'status': 'ok',
            'model': MODEL_ID,
            'control_api': 1,
            'loaded': self.model is not None,
            'busy': self.lock.locked(),
            'device': 'cuda' if self.device.type == 'cuda' else 'cpu',
            'dtype': self.dtype_label,
            'idle_seconds': IDLE_SECONDS,
            'load_count': self.load_count,
            'unload_count': self.unload_count,
            'gpu_memory_fraction': GPU_MEMORY_FRACTION if torch.cuda.is_available() else 0,
            'max_documents': MAX_DOCS,
            'auth_required': bool(_api_key()),
        }

    def release(self):
        if self.lock.acquire(blocking=False):
            try:
                self._unload_locked()
            finally:
                self.lock.release()

    def load(self):
        with self.lock:
            self._load_locked()
            self.last_used = time.monotonic()
            return self.status()

    def unload(self):
        with self.lock:
            self._unload_locked()
            return self.status()

    def score(self, query, documents):
        with self.lock:
            self._load_locked()
            self.last_used = time.monotonic()
            tokenizer = self.tokenizer
            model = self.model
            device = self.device
            scores = []
            total_tokens = 0
            try:
                for start in range(0, len(documents), BATCH_SIZE):
                    batch = documents[start:start + BATCH_SIZE]
                    pairs = [(query, doc) for doc in batch]
                    encoded = tokenizer(
                        pairs,
                        padding=True,
                        truncation=True,
                        max_length=MAX_TOKENS,
                        return_tensors='pt',
                    )
                    attention = encoded.get('attention_mask')
                    if attention is not None:
                        total_tokens += int(attention.sum().item())
                    encoded = {k: v.to(device) for k, v in encoded.items()}
                    with torch.inference_mode():
                        logits = model(**encoded).logits
                        if logits.ndim == 1:
                            logits = logits.unsqueeze(-1)
                        logits = logits[:, -1].float()
                        batch_scores = torch.sigmoid(logits).cpu().tolist()
                    for value in batch_scores:
                        if not isinstance(value, (int, float)) or not math.isfinite(value):
                            raise RuntimeError('non-finite relevance score')
                        scores.append(float(value))
                return scores, total_tokens
            finally:
                self.last_used = time.monotonic()


manager = ModelManager()
app = FastAPI(title='Local BGE Reranker', docs_url=None, redoc_url=None, openapi_url=None)


def _parse_document(item, position):
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ('text', 'content', 'document'):
            value = item.get(key)
            if isinstance(value, str):
                return value
            if isinstance(value, dict) and isinstance(value.get('text'), str):
                return value['text']
    raise HTTPException(400, f'documents[{position}] must be a string or contain text')


@app.get('/health')
def health(request: Request):
    _check_access(request)
    return manager.status()


@app.post('/load')
def load_model(request: Request):
    _check_access(request)
    return manager.load()


@app.post('/unload')
def unload_model(request: Request):
    _check_access(request)
    return manager.unload()


@app.get('/v1/models')
@app.get('/models')
def models(request: Request):
    _check_access(request)
    return {'object': 'list', 'data': [{'id': MODEL_ID, 'object': 'model', 'owned_by': 'local'}]}


@app.post('/v1/rerank')
@app.post('/rerank')
async def rerank(request: Request):
    _check_access(request)
    body_bytes = await request.body()
    if len(body_bytes) > MAX_BODY_BYTES:
        raise HTTPException(413, 'Request body is too large')
    try:
        payload = json.loads(body_bytes or b'{}')
    except ValueError:
        raise HTTPException(400, 'Request body must be valid JSON')
    if not isinstance(payload, dict):
        raise HTTPException(400, 'Request body must be a JSON object')

    query = payload.get('query')
    if not isinstance(query, str) or not query.strip():
        raise HTTPException(400, 'query must be a non-empty string')
    if len(query) > MAX_QUERY_CHARS:
        raise HTTPException(400, f'query exceeds {MAX_QUERY_CHARS} characters')

    raw_docs = payload.get('documents')
    if not isinstance(raw_docs, list) or not raw_docs:
        raise HTTPException(400, 'documents must be a non-empty list')
    if len(raw_docs) > MAX_DOCS:
        raise HTTPException(400, f'documents exceeds {MAX_DOCS} items')
    documents = []
    for index, item in enumerate(raw_docs):
        text = _parse_document(item, index)
        if len(text) > MAX_DOC_CHARS:
            raise HTTPException(400, f'documents[{index}] exceeds {MAX_DOC_CHARS} characters')
        documents.append(text)

    top_n = payload.get('top_n')
    if top_n is None:
        top_n = len(documents)
    elif isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise HTTPException(400, 'top_n must be a positive integer')
    top_n = min(top_n, len(documents))

    return_documents = payload.get('return_documents', False)
    if not isinstance(return_documents, bool):
        raise HTTPException(400, 'return_documents must be a boolean')

    requested_model = payload.get('model')
    if requested_model is not None and not isinstance(requested_model, str):
        raise HTTPException(400, 'model must be a string')

    started = time.monotonic()
    try:
        scores, total_tokens = await run_in_threadpool(manager.score, query, documents)
    except HTTPException:
        raise
    except RuntimeError as exc:
        log.error('inference failed: %s', exc)
        if 'out of memory' in str(exc).lower():
            manager.release()
            raise HTTPException(503, 'GPU memory unavailable; model released for retry')
        raise HTTPException(503, 'Reranker unavailable')

    ranked = sorted(
        ({"index": i, "relevance_score": scores[i]} for i in range(len(scores))),
        key=lambda item: (-item['relevance_score'], item['index']),
    )[:top_n]
    if return_documents:
        for item in ranked:
            item['document'] = {'text': documents[item['index']]}
    elapsed = time.monotonic() - started
    log.info(
        'rerank ok: docs=%d top_n=%d tokens=%d elapsed_ms=%.1f',
        len(documents), top_n, total_tokens, elapsed * 1000,
    )
    return {
        'model': MODEL_ID,
        'results': ranked,
        'usage': {'total_tokens': total_tokens},
    }


@app.on_event('shutdown')
def _shutdown():
    manager._stop.set()
    manager.release()


if __name__ == '__main__':
    _validate_binding()
    log.info(
        'starting reranker: host=%s port=%d model_dir=%s api_key=%s cuda=%s',
        HOST, PORT, str(MODEL_DIR), 'required' if _api_key() else 'none(loopback)', torch.cuda.is_available(),
    )
    uvicorn.run(app, host=HOST, port=PORT, log_level='info', access_log=True)
