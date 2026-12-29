"""Bounded adaptive bisection and early degeneration guards for abnormal ASR windows.

Only generation-limit or strong degenerate repetition triggers a split.
Non-target exceptions propagate untouched. Absolute sample offsets are preserved.
"""
import math
import os
import time

from fastapi import HTTPException

from audio import RATE

# 30s -> 15s -> 7.5s -> 3.75s (default chunks() max window is 30s)
MAX_BISECT_DEPTH = 3
MIN_BISECT_SAMPLES = RATE
REQUEST_BUDGET_SECONDS = float(os.getenv('ASR_REQUEST_BUDGET_SECONDS', '600'))
REPETITION_MIN_REPEATS = 8
REPETITION_MIN_TOKENS = 24
REPETITION_MAX_GRAM = 16

SOFT_MAX_NEW_TOKENS = int(os.getenv('ASR_SOFT_MAX_TOKENS', '288'))
HARD_MAX_NEW_TOKENS = int(os.getenv('ASR_HARD_MAX_TOKENS', '1024'))
BASE_WINDOW_SECONDS = 30.0
SOFT_TOKENS_PER_SECOND = SOFT_MAX_NEW_TOKENS / BASE_WINDOW_SECONDS
PRE_SPLIT_SECONDS = 15.0
EARLY_MAX_GRAM = 8
EARLY_LOOKBACK_TOKENS = 48


def adaptive_max_new_tokens(num_samples, hard=False):
    """Scale soft cap by duration (30s~288) with margin; hard cap for deepest retry."""
    if hard:
        return HARD_MAX_NEW_TOKENS
    seconds = num_samples / RATE
    if seconds >= BASE_WINDOW_SECONDS:
        return SOFT_MAX_NEW_TOKENS
    scaled = int(round(seconds * SOFT_TOKENS_PER_SECOND)) + 16
    return max(48, min(SOFT_MAX_NEW_TOKENS, scaled))


def should_presplit(limit_seen, start, end):
    """Once any soft limit was hit, pre-split remaining large windows (~<=15s)."""
    return bool(limit_seen) and (end - start) > int(PRE_SPLIT_SECONDS * RATE)


def pre_split_window(samples, start, end, max_seconds=PRE_SPLIT_SECONDS):
    """Return exact contiguous ~<=max_seconds pieces for a large window."""
    total = end - start
    limit = int(max_seconds * RATE)
    if total <= limit or len(samples) != total or total < 2:
        return [(start, end, samples)]
    pieces = max(2, math.ceil(total / limit))
    base, rem = divmod(total, pieces)
    result = []
    offset = 0
    for index in range(pieces):
        size = base + (1 if index < rem else 0)
        piece_start = start + offset
        piece_end = piece_start + size
        result.append((piece_start, piece_end, samples[offset:offset + size]))
        offset += size
    return result


def early_repetition(token_ids):
    """Detect a strong repetitive suffix during generation at a lower threshold."""
    ids = [int(token) for token in token_ids]
    total = len(ids)
    if total < 8:
        return False
    max_gram = min(EARLY_MAX_GRAM, total // 2)
    for gram_len in range(1, max_gram + 1):
        unit = tuple(ids[-gram_len:])
        runs = 1
        pos = total - gram_len
        while pos >= gram_len and tuple(ids[pos - gram_len:pos]) == unit:
            runs += 1
            pos -= gram_len
        required = 12 if gram_len == 1 else (6 if gram_len == 2 else 4)
        if runs >= required:
            return True
    return False


def is_degenerate_repetition(token_ids):
    """Detect strong consecutive n-gram repetition dominating generated tokens."""
    ids = [int(token) for token in token_ids]
    total = len(ids)
    if total < 16:
        return False
    max_gram = min(REPETITION_MAX_GRAM, total // REPETITION_MIN_REPEATS)
    for gram_len in range(1, max_gram + 1):
        i = 0
        while i + gram_len <= total:
            gram = tuple(ids[i:i + gram_len])
            run = 1
            j = i + gram_len
            while j + gram_len <= total and tuple(ids[j:j + gram_len]) == gram:
                run += 1
                j += gram_len
            covered = run * gram_len
            if (
                run >= REPETITION_MIN_REPEATS
                and covered >= REPETITION_MIN_TOKENS
                and (covered * 2 >= total or run >= REPETITION_MIN_REPEATS * 2)
            ):
                return True
            i = j if run > 1 else i + 1
    return False


def _window_reason_error(reason, start, end):
    window = f'{start / RATE:.2f}-{end / RATE:.2f}s'
    if reason == 'limit':
        detail = f'Generation limit reached, transcription incomplete (window {window})'
    elif reason == 'repetition':
        detail = f'Degenerate transcription output (repetition) (window {window})'
    else:
        raise RuntimeError(f'Unknown generation failure reason: {reason}')
    return HTTPException(422, detail)


def transcribe_adaptive(
    samples,
    start,
    end,
    generate_window,
    *,
    deadline=None,
    max_depth=MAX_BISECT_DEPTH,
    min_samples=MIN_BISECT_SAMPLES,
    allow_drop_repetition=False,
    on_skip=None,
):
    """Return [(start, end, parsed_result), ...] with absolute sample ranges.

    `generate_window(samples, start, end, hard=False)` returns `(result, reason)`
    where `reason` is None (normal), 'limit', or 'repetition'. Exceptions from
    `generate_window` are non-target errors and propagate unchanged. At max depth
    a soft 'limit' gets one retry with `hard=True` before failing with 422.
    """
    if end <= start or len(samples) != end - start:
        raise ValueError('sample slice does not match its absolute range')

    def visit(s, e, chunk, depth):
        if deadline is not None and time.monotonic() >= deadline:
            raise HTTPException(
                408,
                f'Transcription time budget exceeded (window {s / RATE:.2f}-{e / RATE:.2f}s)',
            )
        result, reason = generate_window(chunk, s, e)
        if reason is None:
            return [(s, e, result)]
        if reason not in ('limit', 'repetition'):
            raise RuntimeError(f'Unknown generation failure reason: {reason}')
        can_split = depth < max_depth and e - s >= min_samples * 2 and len(chunk) >= 2
        if not can_split:
            if deadline is not None and time.monotonic() >= deadline:
                raise HTTPException(
                    408,
                    f'Transcription time budget exceeded (window {s / RATE:.2f}-{e / RATE:.2f}s)',
                )
            result, reason = generate_window(chunk, s, e, hard=True)
            if reason is None:
                return [(s, e, result)]
            if reason not in ('limit', 'repetition'):
                raise RuntimeError(f'Unknown generation failure reason: {reason}')
            if reason == 'repetition' and allow_drop_repetition:
                if on_skip is not None:
                    on_skip(s, e, reason)
                return []
            raise _window_reason_error(reason, s, e)
        mid_rel = len(chunk) // 2
        mid = s + mid_rel
        left = visit(s, mid, chunk[:mid_rel], depth + 1)
        right = visit(mid, e, chunk[mid_rel:], depth + 1)
        return left + right

    return visit(start, end, samples, 0)
