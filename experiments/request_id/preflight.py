import hashlib
import json
import sys

ANCHOR_99 = 'e3e8f9cf30556e6347c1e286d767dd61583d595a0b34ab2cdf9b833be5595621'
ANCHOR_100 = '2a901ba55578075a38d7acfdae777a2caf68b1e81bec634b0654ae9b3ddd2760'
EXCLUDED_INDEX = 22


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_lines(path):
    lines = []
    with open(path, 'rb') as fh:
        for raw in fh:
            if raw.strip():
                lines.append(raw)
    return lines


def parse_all(lines):
    records = []
    bad = 0
    for raw in lines:
        try:
            records.append(json.loads(raw))
        except ValueError:
            bad += 1
    return records, bad


def check_file(label, path, expected_count, anchor, results):
    lines = load_lines(path)
    ok = len(lines) == expected_count
    results.append(ok)
    print(f'{label} line count: {len(lines)} (expected {expected_count}) ... {"PASS" if ok else "FAIL"}')
    records, bad = parse_all(lines)
    ok = bad == 0
    results.append(ok)
    print(f'{label} JSON parse: {len(records)}/{len(lines)} records valid ... {"PASS" if ok else "FAIL"}')
    digest = sha256_of(path)
    ok = digest == anchor
    results.append(ok)
    print(f'{label} sha256: {digest}')
    print(f'{label} sha256 expected: {anchor} ... {"PASS" if ok else "FAIL"}')
    return records


def main():
    if len(sys.argv) < 2:
        print('usage: preflight.py <sample99.jsonl> [sample100.jsonl]')
        return 2
    results = []
    records99 = check_file('sample99', sys.argv[1], 99, ANCHOR_99, results)
    if len(sys.argv) >= 3:
        records100 = check_file('sample100', sys.argv[2], 100, ANCHOR_100, results)
        excluded_id = None
        if len(records100) > EXCLUDED_INDEX:
            excluded_id = records100[EXCLUDED_INDEX].get('id')
        present = True
        if excluded_id is not None:
            present = any(r.get('id') == excluded_id for r in records99)
        ok = excluded_id is not None and not present
        results.append(ok)
        print(f'excluded #{EXCLUDED_INDEX + 1} trajectory {excluded_id} absent from sample99 ... {"PASS" if ok else "FAIL"}')
    else:
        print('sample100 checks ... SKIP (file not provided)')
        print('excluded-trajectory check ... SKIP (needs sample100.jsonl)')
    failed = results.count(False)
    print(f'PREFLIGHT: {"PASS" if failed == 0 else "FAIL"} ({len(results) - failed}/{len(results)} checks passed)')
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
