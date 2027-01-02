"""CPU-only regression tests for interrupted request-ID replays."""

import csv
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


EXPERIMENT = Path(__file__).resolve().parents[1] / 'experiments' / 'request_id'
with patch.object(sys, 'path', [str(EXPERIMENT), *sys.path]):
    replay = runpy.run_path(str(EXPERIMENT / 'replay.py'))
load_done = replay['load_done']


def pair(rep):
    rows = []
    for layout in 'AB' if rep % 2 else 'BA':
        for turn in range(1, 9):
            row = dict(id='trace', policy='changing', rep=rep, layout=layout,
                       round=turn, status='COMPLETE', live=True,
                       cached_tokens=0 if turn == 1 else 496,
                       ttft_ms=1.5e-7, queue_ms=None, output_text='好\n"\\\x01')
            rows.append((json.dumps(row, ensure_ascii=False) + '\n').encode())
    return rows


class TestResume(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / 'records.jsonl'
        self.good = b''.join(pair(1))
        self.keys = {('trace', 'changing', 1, layout) for layout in 'AB'}

    def test_every_byte_cut_keeps_the_previous_pair(self):
        row = pair(2)[0]
        for cut in range(len(row) + 1):
            with self.subTest(cut=cut):
                self.path.write_bytes(self.good + row[:cut])
                self.assertEqual(load_done(self.path), self.keys)
                self.assertEqual(self.path.read_bytes(), self.good)

    def test_torn_second_layout_discards_both_halves(self):
        other = pair(2)
        self.path.write_bytes(self.good + b''.join(other[:11]) + other[11][:-2])
        self.assertEqual(load_done(self.path), self.keys)
        self.assertEqual(self.path.read_bytes(), self.good)

    def test_valid_final_object_without_newline_survives_append(self):
        self.path.write_bytes(self.good[:-1])
        self.assertEqual(load_done(self.path), self.keys)
        with self.path.open('ab') as out:
            out.writelines(pair(2))
        more = {('trace', 'changing', 2, layout) for layout in 'AB'}
        self.assertEqual(load_done(self.path), self.keys | more)
        self.assertEqual(self.path.read_bytes(), self.good + b''.join(pair(2)))

    def test_corruption_is_not_discarded(self):
        for bad in (b'{"id":\n' + self.good, b'{"id":\n', b'{"id":01.',
                    b'{"id":"\xff', b'{"id":"\xe5\n', b'{"id":1}{"id":'):
            with self.subTest(bad=bad[:16]):
                original = self.good + bad
                self.path.write_bytes(original)
                with self.assertRaises((json.JSONDecodeError, UnicodeDecodeError)):
                    load_done(self.path)
                self.assertEqual(self.path.read_bytes(), original)

    def test_failed_cleanup_preserves_checkpoint_for_retry(self):
        original = self.good + b''.join(pair(2)[:11])
        first = self.good.splitlines()[0].decode()
        failures = [(json, 'dumps', [first, OSError('second row')]),
                    (os, 'fsync', OSError('sync')),
                    (os, 'replace', OSError('replace'))]
        for module, operation, error in failures:
            with self.subTest(operation=operation):
                self.path.write_bytes(original)
                with patch.object(module, operation, side_effect=error), self.assertRaises(OSError):
                    load_done(self.path)
                self.assertEqual(self.path.read_bytes(), original)
                self.assertEqual(list(self.path.parent.iterdir()), [self.path])
                self.assertEqual(load_done(self.path), self.keys)
                self.assertEqual(self.path.read_bytes(), self.good)


class TestSummary(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.out = Path(root.name)
        self.path = self.out / 'records.jsonl'
        self.rows = [dict(json.loads(row), policy=policy)
                     for policy in ('changing', 'fixed') for row in pair(1)]

    def summarize(self, **plan):
        self.path.write_text(''.join(json.dumps(r) + '\n' for r in self.rows))
        replay['summarize'](self.path, self.out, **plan)

    def test_paired_medians_exclude_cold_turn_and_hide_ids(self):
        # Changing: three 90% gains, three 0% gains and one 50% gain.
        # The median of the deltas divided by median A would be 9%, not 50%.
        times = [(50, 51)] + [(10, 1)] * 3 + [(100, 100)] * 3 + [(100, 50)]
        for r in self.rows:
            if r['policy'] == 'changing':
                a, b = times[r['round'] - 1]
                r['ttft_ms'] = a if r['layout'] == 'A' else b
            if r['layout'] == 'B' and r['round'] > 1:
                r['cached_tokens'] += 16 if r['policy'] == 'changing' else -16
        self.summarize()
        with (self.out / 'trajectories.csv').open() as f:
            self.assertEqual([list(map(float, row.values())) for row in csv.DictReader(f)],
                             [[1, 9, 50, 16, 0, 0, -16]])

    def test_missing_group_and_extras_cannot_offset_each_other(self):
        for r in self.rows:
            if r['policy'] == 'fixed':
                r['id'] = 'foreign'
        with self.assertRaisesRegex(ValueError, '8 of 16 pairs missing'):
            self.summarize(ids=['trace'], reps=1)
        self.assertFalse((self.out / 'summary.json').exists())

    def test_wholly_missing_repetition(self):
        with self.assertRaisesRegex(ValueError, '16 of 32 pairs missing'):
            self.summarize(ids=['trace'], reps=2)

    def test_invalid_and_duplicate_measurements(self):
        for change in (dict(live=False), dict(ttft_ms=None), dict(ttft_ms=0),
                       dict(ttft_ms=float('nan')), dict(cached_tokens=None),
                       dict(cached_tokens=16), dict(round=2)):
            with self.subTest(change=change), patch.dict(self.rows[0], change):
                with self.assertRaisesRegex(ValueError, '8 of 16 pairs missing'):
                    self.summarize()
        self.rows.append(self.rows[-1])
        with self.assertRaisesRegex(ValueError, '8 of 16 pairs missing'):
            self.summarize()

    def test_cli_failure_then_resume(self):
        sample = self.out / 'sample.jsonl'
        sample.write_text('{"id":"trace"}')
        args = ['replay.py', '--base-url', 'unused', '--sample', str(sample),
                '--outdir', str(self.out), '--tokenizer', 'unused', '--reps', '1']
        tok = SimpleNamespace(from_pretrained=lambda path: None)
        cold = dict(cached_tokens=0, ttft_ms=10)
        warm = dict(cached_tokens=16, ttft_ms=5)
        layout = [cold] + [warm] * 7
        calls = [cold, warm] + layout * 4
        calls[4] = TimeoutError('one request failed')
        seq = {k: [None] * 8 for k in 'AB'}
        send = Mock(side_effect=calls)
        log = io.StringIO()
        with patch.object(sys, 'argv', args), redirect_stdout(log), \
                patch.dict(sys.modules, {'transformers': SimpleNamespace(AutoTokenizer=tok)}), \
                patch.object(replay['protocol'], 'render', return_value=seq), \
                patch.dict(replay['main'].__globals__, check_model=lambda _: None,
                           reset_cache=lambda _: None, stream_call=send):
            with self.assertRaisesRegex(SystemExit, '8 of 16 pairs missing.*1 missing or invalid'):
                replay['main']()
            self.assertNotIn('done', log.getvalue())
            self.assertTrue((self.out / 'calls.csv').exists())
            for filename in ('summary.json', 'pairs.csv', 'trajectories.csv'):
                self.assertFalse((self.out / filename).exists())
            send.reset_mock()
            send.side_effect = [cold, warm] + layout * 2
            replay['main']()
            self.assertEqual(send.call_count, 18)
            self.assertTrue(log.getvalue().endswith('done\n'))
            self.assertEqual(len(self.path.read_text().splitlines()), 32)


if __name__ == '__main__':
    unittest.main()
