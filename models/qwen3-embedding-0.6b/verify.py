import json
import math
import time
from pathlib import Path
from urllib.request import Request, urlopen

BASE = 'http://127.0.0.1:18082/v1'
MODEL = 'text-embedding-qwen3-embedding-0.6b'


def embed(text):
    body = json.dumps({'model': MODEL, 'input': text, 'encoding_format': 'float'}).encode()
    start = time.perf_counter()
    request = Request(BASE + '/embeddings', body, {'Content-Type': 'application/json'})
    with urlopen(request, timeout=60) as response:
        data = json.load(response)['data']
    ms = round((time.perf_counter() - start) * 1000, 2)
    count = 1 if isinstance(text, str) else len(text)
    if [row['index'] for row in data] != list(range(count)):
        raise ValueError('Incorrect number or order of vectors')
    vectors = [row['embedding'] for row in data]
    for vector in vectors:
        if len(vector) != 1024 or not math.isclose(math.hypot(*vector), 1, abs_tol=1e-5):
            raise ValueError('Expected normalized 1024-dimensional vectors')
    return vectors, ms


if __name__ == '__main__':
    with urlopen(BASE + '/models', timeout=5) as response:
        model = json.load(response)['data'][0]
    if model['id'] != MODEL or model['meta']['ftype'] != 'Q8_0':
        raise ValueError('Unexpected model')
    query = '中国的首都是哪里？'
    (single,), single_ms = embed(query)
    (q, related, other), batch_ms = embed([query, '北京是中国的首都。', '香蕉是一种热带水果。'])
    _, batch8_ms = embed([query, "上海", "北京", "语音识别", "文档", "城市", "检索", "知识库"])
    scores = [math.sumprod(q, v) for v in (related, other, single)]
    if not (scores[0] > scores[1] and scores[2] > 0.999):
        raise ValueError(f'Unexpected similarity scores {scores}')
    report = dict(model=MODEL, dimensions=len(q), norm=math.hypot(*q), related=scores[0],
                  unrelated=scores[1], repeat=scores[2], single_ms=single_ms, batch3_ms=batch_ms, batch8_ms=batch8_ms)
    folder = Path(__file__).resolve().parents[3] / 'Qwen3-Embedding-0.6B' / 'results'
    folder.mkdir(exist_ok=True)
    result = json.dumps(report, indent=2)
    (folder / 'verification.json').write_text(result + '\n', encoding='utf-8')
    print(result)
