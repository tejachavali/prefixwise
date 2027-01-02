import argparse
import csv
import json
import math
import os
import re
import statistics
import tempfile
import time
import urllib.request
from collections import Counter
from itertools import product

import protocol

MODEL = 'qwen3-4b'
POLICIES = ('changing', 'fixed')


def post_json(base, path, payload, timeout=600):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode('utf-8')


def get_json(base, path, timeout=60):
    req = urllib.request.Request(base + path)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def check_model(base):
    try:
        body = get_json(base, '/v1/models')
    except Exception as exc:
        raise RuntimeError(f'could not query /v1/models: {exc}')
    ids = [m.get('id') for m in body.get('data', [])]
    if MODEL not in ids:
        raise RuntimeError(
            f'served model mismatch: replay sends {MODEL!r} but the '
            f'server offers {ids}')


def reset_cache(base):
    status, body = post_json(base, '/reset_prefix_cache', {})
    if status != 200:
        raise RuntimeError(f'cache reset failed: {status} {body[:200]}')
    try:
        parsed = json.loads(body)
    except ValueError:
        raise RuntimeError(
            f'cache reset returned a non-JSON body: {body[:200]}')
    if parsed.get('success') is not True:
        raise RuntimeError(
            f'cache reset not confirmed successful: {body[:200]}')


def stream_call(base, token_ids):
    payload = {
        'model': MODEL,
        'prompt': token_ids,
        'temperature': 0,
        'max_tokens': 8,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    req = urllib.request.Request(
        base + '/v1/completions',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    started = time.perf_counter()
    ttft_ms = None
    usage = None
    metrics = None
    text_parts = []
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode('utf-8').strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            chunk = json.loads(data)
            if chunk.get('usage'):
                usage = chunk['usage']
            found = chunk.get('metrics')
            if not found and usage:
                found = usage.get('metrics')
            if found:
                metrics = found
            for choice in chunk.get('choices', []):
                piece = choice.get('text', '')
                if piece:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - started) * 1000.0
                    text_parts.append(piece)
    cached = None
    prompt_tokens = None
    if usage:
        prompt_tokens = usage.get('prompt_tokens')
        details = usage.get('prompt_tokens_details') or {}
        cached = details.get('cached_tokens')
    return {
        'ttft_ms': ttft_ms,
        'engine_ttft_ms': metrics.get('time_to_first_token_ms')
        if metrics else None,
        'queue_ms': metrics.get('queue_time_ms') if metrics else None,
        'cached_tokens': cached,
        'prompt_tokens': prompt_tokens,
        'output_text': ''.join(text_parts),
    }


def group_key(rec):
    return (rec['id'], rec['policy'], rec['rep'], rec['layout'])


def valid_call(rec):
    ttft = rec.get('ttft_ms')
    cached = rec.get('cached_tokens')
    return (rec.get('status') == 'COMPLETE' and rec.get('live') is True
            and type(ttft) in (int, float) and math.isfinite(ttft) and ttft > 0
            and type(cached) is int and cached >= 0
            and (rec['round'] != 1 or cached == 0))


def group_complete(grows):
    if len(grows) != protocol.CALLS:
        return False
    return (all(valid_call(rec) for rec in grows)
            and sorted(rec['round'] for rec in grows) == list(range(1, protocol.CALLS + 1)))


def _incomplete_object(error):
    doc = error.doc
    if not doc.lstrip().startswith('{'):
        return False
    if error.msg.startswith('Unterminated string'):
        return True
    if error.pos >= len(doc):
        return True
    tail = doc[error.pos:]
    if error.msg == 'Invalid \\uXXXX escape':
        return re.fullmatch(r'u[0-9a-fA-F]{0,4}', tail) is not None
    if error.msg == 'Expecting value':
        if tail == '-':
            return True
        return any(tail != lit and lit.startswith(tail) for lit in ('true', 'false', 'null'))
    if error.msg == "Expecting ',' delimiter" and re.fullmatch(r'\.|[eE][+-]?', tail):
        try:
            json.loads(doc + '0')
        except json.JSONDecodeError as probe:
            return probe.pos >= len(doc) + 1
        return True
    return False


def _read_checkpoint(path):
    rows = []
    repair_tail = False
    with open(path, 'rb') as fh:
        raw_lines = fh.readlines()
    last = len(raw_lines) - 1
    for i, raw in enumerate(raw_lines):
        if not raw.strip():
            continue
        is_tail = i == last and not raw.endswith(b'\n')
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError as error:
            if is_tail and error.reason == 'unexpected end of data' and error.start > 0:
                prefix = raw[:error.start].decode('utf-8') + '\ufffd'
                try:
                    json.loads(prefix)
                except json.JSONDecodeError as json_error:
                    if _incomplete_object(json_error):
                        repair_tail = True
                        continue
            raise
        try:
            rows.append(json.loads(text))
        except json.JSONDecodeError as error:
            if is_tail and _incomplete_object(error):
                repair_tail = True
                continue
            raise
        if is_tail:
            repair_tail = True
    return rows, repair_tail


def _replace_checkpoint(path, records):
    directory = os.path.dirname(os.path.abspath(path))
    tmp = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=directory, delete=False)
    tmp_path = tmp.name
    try:
        with tmp:
            for rec in records:
                tmp.write(json.dumps(rec, ensure_ascii=False) + '\n')
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def load_done(path):
    done = set()
    if not os.path.exists(path):
        return done
    rows, repair_tail = _read_checkpoint(path)
    pairs = {}
    for idx, rec in enumerate(rows):
        pair = pairs.setdefault((rec['id'], rec['policy'], rec['rep']), {})
        pair.setdefault(rec['layout'], []).append(idx)
    kept_idx = set()
    for (rid, policy, rep), by_layout in pairs.items():
        a_rows = [rows[i] for i in by_layout.get('A', [])]
        b_rows = [rows[i] for i in by_layout.get('B', [])]
        if group_complete(a_rows) and group_complete(b_rows):
            done.add((rid, policy, rep, 'A'))
            done.add((rid, policy, rep, 'B'))
            kept_idx.update(by_layout['A'])
            kept_idx.update(by_layout['B'])
    if repair_tail or len(kept_idx) != len(rows):
        _replace_checkpoint(
            path,
            (rec for i, rec in enumerate(rows) if i in kept_idx)
        )
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', required=True)
    ap.add_argument('--sample', required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--reps', type=int, default=4)
    args = ap.parse_args()
    if args.reps < 1:
        ap.error('--reps must be a positive integer')

    with open(args.sample) as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    ids = [r['id'] for r in records]
    if not ids or len(set(ids)) != len(ids):
        ap.error('--sample must contain nonempty, unique trajectories')

    from transformers import AutoTokenizer

    os.makedirs(args.outdir, exist_ok=True)
    check_model(args.base_url)
    records_path = os.path.join(args.outdir, 'records.jsonl')
    done = load_done(records_path)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rendered = {}
    for serial, rec in enumerate(records, start=1):
        for policy in POLICIES:
            rendered[(rec['id'], policy)] = protocol.render(
                tok, rec, serial, policy)

    probe = rendered[(records[0]['id'], 'fixed')]['A'][0]
    reset_cache(args.base_url)
    first = stream_call(args.base_url, probe)
    second = stream_call(args.base_url, probe)
    if first['cached_tokens'] != 0 or not second['cached_tokens']:
        raise RuntimeError(f'warmup check failed: {first} vs {second}')
    print('warmup cold/hot check passed')

    with open(records_path, 'a') as out:
        for policy in POLICIES:
            for rep in range(1, args.reps + 1):
                for rec in records:
                    for layout in ('A', 'B') if rep % 2 == 1 else ('B', 'A'):
                        key = (rec['id'], policy, rep, layout)
                        if key in done:
                            continue
                        seq = rendered[(rec['id'], policy)][layout]
                        reset_cache(args.base_url)
                        for call in range(protocol.CALLS):
                            row = {
                                'id': rec['id'],
                                'policy': policy,
                                'rep': rep,
                                'layout': layout,
                                'round': call + 1,
                                'status': 'COMPLETE',
                                'live': True,
                            }
                            try:
                                got = stream_call(args.base_url, seq[call])
                                row.update(got)
                                if call == 0 and got['cached_tokens'] not in (0, None):
                                    row['status'] = 'BAD_FIRST_ROUND_CACHE'
                                if got['cached_tokens'] is None or got['ttft_ms'] is None:
                                    row['status'] = 'INCOMPLETE'
                            except Exception as exc:
                                row['status'] = 'FAILED'
                                row['error'] = str(exc)[:300]
                            out.write(json.dumps(row, ensure_ascii=False) + '\n')
                            out.flush()
    try:
        summarize(records_path, args.outdir, ids=ids, reps=args.reps)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print('done')


def _write_trajectories(outdir, ids, pairs):
    # Use only the sample ordinal and numeric medians. Never export trace IDs.
    follow = {}
    for p in pairs:
        if p['round'] > 1:
            follow.setdefault((p['id'], p['policy']), []).append(p)
    header = ['trajectory']
    for policy in POLICIES:
        header.extend([f'{policy}_ttft_saved_ms', f'{policy}_ttft_gain_pct',
                       f'{policy}_cached_gain_tokens'])
    with open(os.path.join(outdir, 'trajectories.csv'), 'w', newline='') as fh:
        writer = csv.writer(fh, lineterminator='\n')
        writer.writerow(header)
        for ordinal, tid in enumerate(ids, 1):
            row = [ordinal]
            for policy in POLICIES:
                group = follow[tid, policy]
                row.extend([
                    statistics.median(p['ttft_diff_a_minus_b_ms'] for p in group),
                    statistics.median(100 * p['ttft_diff_a_minus_b_ms'] / p['ttft_a_ms']
                                      for p in group),
                    statistics.median(p['cached_diff_b_minus_a'] for p in group),
                ])
            writer.writerow(row)


def summarize(records_path, outdir, *, ids=None, reps=None):
    """The CLI passes the full plan so even wholly absent groups are detected."""
    rows = []
    with open(records_path) as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    with open(os.path.join(outdir, 'calls.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'policy', 'rep', 'layout', 'round',
                    'prompt_tokens', 'cached_tokens', 'ttft_ms',
                    'engine_ttft_ms', 'queue_ms', 'status'])
        for r in rows:
            w.writerow([r['id'], r['policy'], r['rep'], r['layout'],
                        r['round'], r.get('prompt_tokens'), r.get('cached_tokens'),
                        r.get('ttft_ms'), r.get('engine_ttft_ms'),
                        r.get('queue_ms'), r['status']])
    by_group = {}
    for r in rows:
        by_group.setdefault(group_key(r), []).append(r)
    if ids is None:
        ids = list(dict.fromkeys(r['id'] for r in rows))
    if reps is None:
        reps = max((r['rep'] for r in rows), default=0)
    if not ids or len(set(ids)) != len(ids) or reps < 1:
        raise ValueError('Expected unique trajectories and at least one repetition')

    planned = set(product(ids, POLICIES, range(1, reps + 1)))
    unexpected = {key for key in by_group
                  if key[:3] not in planned or key[3] not in ('A', 'B')}
    complete = {key for key in planned
                if all(group_complete(by_group.get((*key, layout), [])) for layout in 'AB')}
    if complete != planned or unexpected:
        # One failed call invalidates all eight pairs in a warm-cache sequence.
        missing = 0
        for key in planned - complete:
            counts = [Counter(r['round'] for r in by_group.get((*key, layout), [])
                              if valid_call(r)) for layout in 'AB']
            missing += sum(any(c[turn] != 1 for c in counts)
                           for turn in range(1, protocol.CALLS + 1))
        expected = len(planned) * protocol.CALLS
        usable = len(complete) * protocol.CALLS
        raise ValueError(
            f'Incomplete replay: {expected - usable} of {expected} pairs missing '
            f'after group checks ({missing} missing or invalid turn pairs, '
            f'{len(unexpected)} unexpected groups). Check calls.csv and the run settings.')

    grouped = {}
    for r in rows:
        key = (r['id'], r['policy'], r['rep'], r['round'])
        grouped.setdefault(key, {})[r['layout']] = r
    pairs = []
    for (tid, policy, rep, rnd), both in sorted(grouped.items()):
        a, b = both['A'], both['B']
        pairs.append({
            'id': tid, 'policy': policy, 'rep': rep, 'round': rnd,
            'cached_a': a['cached_tokens'], 'cached_b': b['cached_tokens'],
            'cached_diff_b_minus_a': b['cached_tokens'] - a['cached_tokens'],
            'ttft_a_ms': a['ttft_ms'], 'ttft_b_ms': b['ttft_ms'],
            'ttft_diff_a_minus_b_ms': a['ttft_ms'] - b['ttft_ms'],
        })
    with open(os.path.join(outdir, 'pairs.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(pairs[0]))
        w.writeheader()
        w.writerows(pairs)
    _write_trajectories(outdir, ids, pairs)
    summary = {}
    for policy in POLICIES:
        summary[policy] = {}
        for rnd in range(1, protocol.CALLS + 1):
            sel = [p for p in pairs if p['policy'] == policy and p['round'] == rnd]
            if not sel:
                continue
            summary[policy][f'round_{rnd}'] = {
                'pairs': len(sel),
                'median_cached_diff_b_minus_a': statistics.median(
                    p['cached_diff_b_minus_a'] for p in sel),
                'median_ttft_diff_a_minus_b_ms': statistics.median(
                    p['ttft_diff_a_minus_b_ms'] for p in sel),
            }
        follow = [p for p in pairs if p['policy'] == policy and p['round'] >= 2]
        if follow:
            summary[policy]['rounds_2_8'] = {
                'pairs': len(follow),
                'median_cached_diff_b_minus_a': statistics.median(
                    p['cached_diff_b_minus_a'] for p in follow),
                'median_ttft_diff_a_minus_b_ms': statistics.median(
                    p['ttft_diff_a_minus_b_ms'] for p in follow),
            }
    with open(os.path.join(outdir, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
