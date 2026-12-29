import time

from fastapi import HTTPException

from adaptive import (
    adaptive_max_new_tokens,
    early_repetition,
    is_degenerate_repetition,
    pre_split_window,
    should_presplit,
    transcribe_adaptive,
)
from audio import RATE, subtitles


def make_samples(start, end):
    return list(range(start, end))


def expect_http(fn, status):
    try:
        fn()
    except HTTPException as exc:
        assert exc.status_code == status, (exc.status_code, exc.detail)
        return str(exc.detail)
    raise AssertionError(f'expected HTTPException {status}')


def test_normal():
    start = 600 * RATE
    end = start + 30 * RATE
    calls = []

    def gen(chunk, s, e, hard=False):
        calls.append((len(chunk), s, e, hard))
        return {'transcription': 'normal text', 'language': 'zh'}, None

    pieces = transcribe_adaptive(make_samples(start, end), start, end, gen)
    assert len(pieces) == 1
    assert pieces[0][0] == start and pieces[0][1] == end
    assert pieces[0][2]['transcription'] == 'normal text'
    assert calls == [(30 * RATE, start, end, False)]


def test_limit_level1_and_timestamps():
    start = 600 * RATE
    end = start + 30 * RATE
    calls = []

    def gen(chunk, s, e, hard=False):
        calls.append((len(chunk), s, e, hard))
        assert chunk[0] == s and chunk[-1] == e - 1
        if len(chunk) > 15 * RATE:
            return None, 'limit'
        return {'transcription': f'seg-{s / RATE:.3f}', 'language': 'zh'}, None

    pieces = transcribe_adaptive(make_samples(start, end), start, end, gen)
    assert [p[0] for p in pieces] == [start, start + 15 * RATE]
    assert [p[1] for p in pieces] == [start + 15 * RATE, end]
    assert sum(p[1] - p[0] for p in pieces) == 30 * RATE
    assert len(calls) == 3
    segments = [
        {'id': i, 'start': p[0] / RATE, 'end': p[1] / RATE, 'text': p[2]['transcription']}
        for i, p in enumerate(pieces)
    ]
    srt = subtitles(segments, 'srt')
    vtt = subtitles(segments, 'vtt')
    assert '00:10:00,000 --> 00:10:15,000' in srt
    assert '00:10:15,000 --> 00:10:30,000' in srt
    assert '00:10:00.000 --> 00:10:15.000' in vtt


def test_limit_level2():
    start = 600 * RATE
    end = start + 30 * RATE
    calls = []

    def gen(chunk, s, e, hard=False):
        calls.append((len(chunk), s, e, hard))
        if len(chunk) > 7.5 * RATE:
            return None, 'limit'
        return {'transcription': 'ok', 'language': 'zh'}, None

    pieces = transcribe_adaptive(make_samples(start, end), start, end, gen)
    q = int(7.5 * RATE)
    assert [p[0] for p in pieces] == [start, start + q, start + 2 * q, start + 3 * q]
    assert [p[1] for p in pieces] == [start + q, start + 2 * q, start + 3 * q, end]
    assert len(calls) == 7


def test_soft_cap_hard_retry_at_max_depth():
    start = 600 * RATE
    end = start + 30 * RATE
    calls = []

    def gen(chunk, s, e, hard=False):
        calls.append((len(chunk), s, e, hard))
        if len(chunk) > int(3.75 * RATE):
            return None, 'limit'
        if not hard:
            return None, 'limit'
        return {'transcription': 'dense', 'language': 'zh'}, None

    pieces = transcribe_adaptive(make_samples(start, end), start, end, gen)
    q = int(3.75 * RATE)
    assert [p[0] for p in pieces] == [start, start + q, start + 2 * q, start + 3 * q,
                                      start + 4 * q, start + 5 * q, start + 6 * q, start + 7 * q]
    assert [p[1] for p in pieces] == [p[0] + q for p in pieces[:-1]] + [end]
    assert all(p[2]['transcription'] == 'dense' for p in pieces)
    hard_calls = [c for c in calls if c[3]]
    assert len(hard_calls) == 8
    assert all(c[0] == q for c in hard_calls)


def test_persistent_limit_and_repetition():
    start = 600 * RATE
    end = start + 30 * RATE
    calls = []

    def gen_limit(chunk, s, e, hard=False):
        calls.append((len(chunk), s, e, hard))
        return None, 'limit'

    detail = expect_http(
        lambda: transcribe_adaptive(make_samples(start, end), start, end, gen_limit),
        422,
    )
    assert 'Generation limit reached' in detail
    assert '(window 600.00-603.75s)' in detail
    assert 'SECRET' not in detail
    assert len(calls) == 5  # root->left->left->left soft + one hard retry

    def gen_repeat(chunk, s, e, hard=False):
        return None, 'repetition'

    detail = expect_http(
        lambda: transcribe_adaptive(make_samples(start, end), start, end, gen_repeat),
        422,
    )
    assert 'repetition' in detail and '(window 600.00-603.75s)' in detail
    assert 'SECRET' not in detail


def test_non_target_exception_propagates():
    start = 600 * RATE
    end = start + 30 * RATE
    calls = []

    def gen_value_error(chunk, s, e, hard=False):
        calls.append((len(chunk), s, e, hard))
        raise ValueError('boom')

    try:
        transcribe_adaptive(make_samples(start, end), start, end, gen_value_error)
        raise AssertionError('expected ValueError')
    except ValueError as exc:
        assert str(exc) == 'boom'
    assert len(calls) == 1

    calls = []

    def gen_mid_http(chunk, s, e, hard=False):
        calls.append((len(chunk), s, e, hard))
        if len(chunk) > 15 * RATE:
            return None, 'limit'
        raise HTTPException(503, 'upstream unavailable')

    detail = expect_http(
        lambda: transcribe_adaptive(make_samples(start, end), start, end, gen_mid_http),
        503,
    )
    assert detail == 'upstream unavailable'
    assert len(calls) == 2


def test_odd_length_contiguous_and_deadline():
    start = 601 * RATE + 123
    end = start + 480001
    calls = []

    def gen(chunk, s, e, hard=False):
        calls.append((len(chunk), s, e, hard))
        if len(chunk) > 240001:
            return None, 'limit'
        return {'transcription': 'x', 'language': 'zh'}, None

    pieces = transcribe_adaptive(make_samples(start, end), start, end, gen)
    assert len(pieces) == 2
    assert pieces[0][0] == start
    assert pieces[1][0] == pieces[0][1] == start + 240000
    assert pieces[1][1] == end
    assert sum(p[1] - p[0] for p in pieces) == end - start

    calls = []

    def gen_should_not_run(chunk, s, e, hard=False):
        calls.append((len(chunk), s, e, hard))
        return {'transcription': 'x', 'language': 'zh'}, None

    detail = expect_http(
        lambda: transcribe_adaptive(
            make_samples(start, end),
            start,
            end,
            gen_should_not_run,
            deadline=time.monotonic() - 1,
        ),
        408,
    )
    assert 'time budget exceeded' in detail and 'window' in detail
    assert 'SECRET' not in detail
    assert calls == []


def test_unknown_reason_and_detector():
    start = 0
    end = 10 * RATE

    def gen_bad(chunk, s, e, hard=False):
        return None, 'unexpected'

    try:
        transcribe_adaptive(make_samples(start, end), start, end, gen_bad)
        raise AssertionError('expected RuntimeError')
    except RuntimeError:
        pass

    assert not is_degenerate_repetition(list(range(100)))
    assert not is_degenerate_repetition([5] * 6)
    assert not is_degenerate_repetition([1, 2, 3] * 3 + list(range(100, 160)))
    assert is_degenerate_repetition([7, 8, 9] * 20)
    assert is_degenerate_repetition([5] * 30)


def test_early_repetition_and_soft_cap():
    assert not early_repetition(list(range(32)))
    assert not early_repetition([5] * 11)
    assert early_repetition([5] * 12)
    assert not early_repetition([7, 8] * 5)
    assert early_repetition([7, 8] * 6)
    assert not early_repetition([1, 2, 3] * 3)
    assert early_repetition([1, 2, 3] * 4)
    assert early_repetition(list(range(10)) + [1, 2, 3] * 4)

    assert adaptive_max_new_tokens(30 * RATE) == 288
    assert adaptive_max_new_tokens(15 * RATE) == 160
    assert adaptive_max_new_tokens(int(7.5 * RATE)) == 88
    assert adaptive_max_new_tokens(int(3.75 * RATE)) == 52
    assert adaptive_max_new_tokens(RATE // 10) == 48
    assert adaptive_max_new_tokens(30 * RATE, hard=True) == 1024
    assert adaptive_max_new_tokens(int(3.75 * RATE), hard=True) == 1024


def test_presplit_and_long_window_continuous_abnormal():
    start = 600 * RATE
    end = start + 30 * RATE
    parts = pre_split_window(make_samples(start, end), start, end)
    assert len(parts) == 2
    assert parts[0][0] == start and parts[0][1] == start + 15 * RATE
    assert parts[1][0] == parts[0][1] and parts[1][1] == end
    assert sum(len(p[2]) for p in parts) == end - start
    assert not should_presplit(False, start, end)
    assert should_presplit(True, start, end)
    assert not should_presplit(True, start, start + 10 * RATE)

    # Simulate two consecutive 30s windows: first soft-limits, second is pre-split.
    state = {'limit_seen': False}
    pieces_all = []
    calls = []

    def gen(chunk, s, e, hard=False):
        calls.append((len(chunk), s, e, hard))
        if len(chunk) > 15 * RATE:
            return None, 'limit'
        return {'transcription': 'ok', 'language': 'zh'}, None

    def wrapped(ch, s, e, hard=False):
        out = gen(ch, s, e, hard)
        if out[1] == 'limit':
            state['limit_seen'] = True
        return out

    for win_start, win_end in [(start, end), (end, end + 30 * RATE)]:
        if should_presplit(state['limit_seen'], win_start, win_end):
            window_parts = pre_split_window(make_samples(win_start, win_end), win_start, win_end)
        else:
            window_parts = [(win_start, win_end, make_samples(win_start, win_end))]
        for ps, pe, chunk in window_parts:
            pieces_all.extend(transcribe_adaptive(chunk, ps, pe, wrapped))

    # Second 30s window must have been directly pre-split into two 15s calls,
    # not attempted as a 30s soft-limit window.
    thirty_second_calls = [c for c in calls if c[0] == 30 * RATE]
    assert len(thirty_second_calls) == 1
    assert len(pieces_all) == 4
    assert pieces_all[0][0] == start and pieces_all[-1][1] == end + 30 * RATE
    for a, b in zip(pieces_all, pieces_all[1:]):
        assert a[1] == b[0], (a, b)


def test_repetition_hard_retry_recovers():
    start = 600 * RATE
    end = start + 30 * RATE
    bad_s = start + int(3.75 * RATE)
    bad_e = bad_s + int(3.75 * RATE)
    calls = []

    def gen(chunk, s, e, hard=False):
        calls.append((len(chunk), s, e, hard))
        if s == bad_s and e == bad_e:
            return ({'transcription': 'recovered', 'language': 'zh'}, None) if hard else (None, 'repetition')
        if s <= bad_s and e >= bad_e:
            return None, 'repetition'
        return {'transcription': 'ok', 'language': 'zh'}, None

    pieces = transcribe_adaptive(make_samples(start, end), start, end, gen)
    assert any(p[0] == bad_s and p[1] == bad_e and p[2]['transcription'] == 'recovered' for p in pieces)
    assert any(c[1] == bad_s and c[2] == bad_e and c[3] is True for c in calls)


def test_repetition_drop_when_allowed():
    start = 600 * RATE
    end = start + 30 * RATE
    q = int(3.75 * RATE)
    bad_s = start + 2 * q
    bad_e = bad_s + q
    skipped = []

    def gen(chunk, s, e, hard=False):
        if s <= bad_s and e >= bad_e:
            return None, 'repetition'
        return {'transcription': f'seg-{s}', 'language': 'zh'}, None

    pieces = transcribe_adaptive(
        make_samples(start, end),
        start,
        end,
        gen,
        allow_drop_repetition=True,
        on_skip=lambda s, e, r: skipped.append((s, e, r)),
    )
    assert skipped == [(bad_s, bad_e, 'repetition')]
    assert sum(p[1] - p[0] for p in pieces) == (end - start) - q
    assert not any(p[0] == bad_s and p[1] == bad_e for p in pieces)
    assert pieces[0][0] == start and pieces[-1][1] == end


if __name__ == '__main__':
    for test in (
        test_normal,
        test_limit_level1_and_timestamps,
        test_limit_level2,
        test_soft_cap_hard_retry_at_max_depth,
        test_persistent_limit_and_repetition,
        test_non_target_exception_propagates,
        test_odd_length_contiguous_and_deadline,
        test_unknown_reason_and_detector,
        test_early_repetition_and_soft_cap,
        test_presplit_and_long_window_continuous_abnormal,
        test_repetition_hard_retry_recovers,
        test_repetition_drop_when_allowed,
    ):
        test()
        print('PASS', test.__name__)
    print('ALL_TESTS_PASSED')
