"""CPU-only regression tests for interrupted request-ID replays."""

import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


EXPERIMENT = Path(__file__).resolve().parents[1] / 'experiments' / 'request_id'
# Load the script as the CLI would, without the optional tokenizer dependency.
with patch.object(sys, 'path', [str(EXPERIMENT), *sys.path]), \
        patch.dict(sys.modules, {'transformers': SimpleNamespace(AutoTokenizer=None)}):
    load_done = runpy.run_path(str(EXPERIMENT / 'replay.py'))['load_done']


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


if __name__ == '__main__':
    unittest.main()
