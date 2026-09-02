#!/usr/bin/env python3
"""
Generate a per-user verification test report from test_verification.py output.

Parses one or more log files (full mode and/or passport mode) and produces a
markdown report with:
- Per-user, per-document results (type, file, pass/fail, time, confidence, reason)
- Cross-checks (face match, name match) from the script's own RESULTS block
- Coverage analysis (files on disk vs files tested)
- Failure-pattern matrix (which document types/sizes/countries fail and why)

Usage:
    poetry run python scripts/generate_test_report.py LOG1 [LOG2 ...] [--out PATH]
"""

import argparse
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HEADER_RE = re.compile(r'^(Processing|Testing) (?!(?:Time|Mode|User)\b)([A-Za-z ]+?): (.+?)\s*$')
MISC_HEADER_RE = re.compile(r'^File: (.+?)\s*$')
MISC_TIME_RE = re.compile(r'^Time: ([\d.]+)s')
USER_RE = re.compile(r'^(?:# )?User: (\S+)', re.IGNORECASE)
RESULT_RE = re.compile(r'^Result: (?:✓ PASSED|✗ FAILED|PASS|FAIL)\b')
TIME_RE = re.compile(r'^Processing Time: ([\d.]+)s')
CONF_RE = re.compile(r'^Detection Confidence: ([\d.]+)%')
OVERALL_CONF_RE = re.compile(r'^Confidence: ([\d.]+)%')
ERROR_RE = re.compile(r'^(?:  )?(?:Validation )?Error: (.+)$')
MISSING_RE = re.compile(r'^      Missing: (.+)$')
SUMMARY_USER_RE = re.compile(r'^USER: (\S+)\s*$')
SUMMARY_DOCS_RE = re.compile(r'^Documents: (.+)$')
CROSSCHECK_RE = re.compile(r'^  (Face Match|ID Card Name Match|Bank Name Match|PAN Name Match|.*Name Match): (✓ PASSED|✗ FAILED|⚠️ SKIPPED)(?: \(([\d.]+)%\))?')
TOTAL_RE = re.compile(r'^(Total Users|Fully Verified|Partial/Failed): (.+)$')

TYPE_NORMALIZE = {
    'Selfie': 'selfie',
    'Passport': 'passport',
    'Bank Statement': 'bank_statement',
    'ID Card': 'id_card',
    'PAN Card': 'pan_card',
    'Auto Document': 'auto',
}


def classify_reason(error: str) -> str:
    """Bucket a failure error string into a short reason."""
    e = error.lower()
    if "expired or has insufficient validity" in e:
        return "expiry check (doc expired or misread)"
    if "invalid image format" in e:
        return "unsupported format (preprocessing)"
    if "face match confidence" in e:
        return "face match below threshold"
    if "name matching failed" in e or "name match" in e and "failed" in e:
        return "name match below threshold"
    if "account number" in e and ("no account" in e or "missing" in e):
        return "account number missing"
    if "not found in swift" in e or "bank name or country missing" in e:
        return "bank not recognized (SWIFT lookup)"
    if "too old" in e:
        return "statement too old"
    if "worldcheck" in e:
        return "worldcheck screening"
    if "str' object has no attribute" in e:
        return "CODE BUG: attribute error"
    if "failed at step" in e:
        m = re.search(r'failed at step (\w+)', e)
        return f"failed at step: {m.group(1)}" if m else "pipeline step failed"
    if "missing required fields" in e:
        fields = re.search(r'missing required fields: (.+)$', e)
        return f"missing fields: {fields.group(1)}" if fields else "missing required fields"
    if "mrz" in e:
        return "MRZ extraction"
    if "tamper" in e or "forgery" in e or "authentic" in e:
        return "forgery detection"
    return (error[:80] + "…") if len(error) > 80 else error


def parse_log(path: Path):
    """Parse one log file. Returns (docs, summaries, totals)."""
    docs = []
    summaries = {}
    totals = {}

    cur_user = None
    cur_doc = None

    def close_doc():
        nonlocal cur_doc
        if cur_doc is not None:
            # Keep first occurrence (dedupe repeated header prints)
            key = (cur_doc['user'], cur_doc['file'])
            if not any((d['user'], d['file']) == key for d in docs):
                docs.append(cur_doc)
            cur_doc = None

    in_summary_block = False

    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.rstrip('\n')

            if 'FULL VERIFICATION RESULTS' in line:
                in_summary_block = True
                continue
            if line.startswith('SUMMARY') and set(line.strip()) == {'='}:
                in_summary_block = False
                continue

            if not in_summary_block:
                m = USER_RE.match(line)
                if m:
                    close_doc()
                    cur_user = m.group(1)
                    continue
                m = HEADER_RE.match(line)
                if m and cur_user:
                    close_doc()
                    cur_doc = {
                        'user': cur_user,
                        'type': TYPE_NORMALIZE.get(m.group(2).strip(), m.group(2).strip().lower()),
                        'file': m.group(3).strip(),
                        'result': None, 'time': None, 'confidence': None,
                        'error': '', 'missing': '',
                    }
                    continue
                m = MISC_HEADER_RE.match(line)
                if m and cur_user:
                    close_doc()
                    cur_doc = {
                        'user': cur_user,
                        'type': 'auto (misc)',
                        'file': m.group(1).strip(),
                        'result': None, 'time': None, 'confidence': None,
                        'error': '', 'missing': '',
                    }
                    continue
                if cur_doc is not None:
                    m = MISC_TIME_RE.match(line)
                    if m:
                        cur_doc['time'] = float(m.group(1))
                        continue
                if cur_doc is not None:
                    m = RESULT_RE.match(line)
                    if m:
                        cur_doc['result'] = 'FAIL' if 'FAIL' in m.group(0) else 'PASS'
                        continue
                    m = TIME_RE.match(line)
                    if m:
                        cur_doc['time'] = float(m.group(1))
                        continue
                    m = CONF_RE.match(line) or OVERALL_CONF_RE.match(line)
                    if m:
                        cur_doc['confidence'] = float(m.group(1))
                        continue
                    m = ERROR_RE.match(line)
                    if m and not cur_doc['error']:
                        cur_doc['error'] = m.group(1).strip()
                        continue
                    m = MISSING_RE.match(line)
                    if m and not cur_doc['missing']:
                        cur_doc['missing'] = m.group(1).strip()
                        continue
            else:
                m = SUMMARY_USER_RE.match(line)
                if m:
                    cur_sum_user = m.group(1)
                    summaries[cur_sum_user] = {'docs': '', 'crosschecks': []}
                    continue
                m = SUMMARY_DOCS_RE.match(line)
                if m and summaries:
                    # Attach to the most recently seen user
                    last = list(summaries.keys())[-1]
                    summaries[last]['docs'] = m.group(1).strip()
                    continue
                m = CROSSCHECK_RE.match(line)
                if m and summaries:
                    last = list(summaries.keys())[-1]
                    summaries[last]['crosschecks'].append(
                        f"{m.group(1)}: {m.group(2)}" + (f" ({m.group(3)}%)" if m.group(3) else "")
                    )
                    continue
                m = TOTAL_RE.match(line)
                if m:
                    totals[m.group(1)] = m.group(2).strip()
                    continue

    close_doc()
    return docs, summaries, totals


def scan_disk(base: Path):
    """Files on disk per user (all supported extensions)."""
    exts = {'.jpg', '.jpeg', '.png', '.pdf', '.bmp', '.tiff', '.tif', '.webp'}
    disk = defaultdict(list)
    if base.exists():
        for user_dir in sorted(base.iterdir()):
            if user_dir.is_dir() and not user_dir.name.startswith('.'):
                for f in sorted(user_dir.iterdir()):
                    if f.is_file() and f.suffix.lower() in exts and not f.name.startswith('.'):
                        disk[user_dir.name].append(f.name)
    return disk


def build_report(all_docs, summaries, totals, disk, log_sources, tested_passports_extra):
    lines = []
    ap = lines.append
    ap(f"# Verification Test Report")
    ap(f"")
    ap(f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    ap(f"- **Logs:** {', '.join(str(s) for s in log_sources)}")
    ap(f"- **Test data:** {len(disk)} users, {sum(len(v) for v in disk.values())} files on disk")
    if totals:
        ap(f"- **Script summary:** " + ", ".join(f"{k}={v}" for k, v in totals.items()))
    ap("")

    # ---- Per-user results table ----
    ap("## Per-user results")
    ap("")
    ap("| User | Doc type | File | Result | Time | Conf | Reason |")
    ap("|------|----------|------|--------|------|------|--------|")
    for d in all_docs:
        reason = classify_reason(d['error']) if d['result'] == 'FAIL' else (
            f"missing: {d['missing']}" if d['missing'] and d['result'] == 'FAIL' else "")
        icon = "✅" if d['result'] == 'PASS' else "❌"
        conf = f"{d['confidence']:.0f}%" if d.get('confidence') is not None else ""
        t = f"{d['time']:.1f}s" if d.get('time') else ""
        ap(f"| {d['user']} | {d['type']} | `{d['file']}` | {icon} {d['result']} | {t} | {conf} | {reason} |")
    ap("")

    # ---- Cross-checks ----
    ap("## Cross-checks (from script results block)")
    ap("")
    for user, s in summaries.items():
        if s['docs'] or s['crosschecks']:
            ap(f"**{user}** — {s['docs']}")
            for c in s['crosschecks']:
                ap(f"  - {c}")
    ap("")

    # ---- Pattern matrix ----
    ap("## Failure patterns by document type")
    ap("")
    by_type = defaultdict(lambda: {'pass': 0, 'fail': 0, 'reasons': defaultdict(int)})
    for d in all_docs:
        bucket = by_type[d['type']]
        if d['result'] == 'PASS':
            bucket['pass'] += 1
        else:
            bucket['fail'] += 1
            bucket['reasons'][classify_reason(d['error'])] += 1
    ap("| Doc type | Pass | Fail | Top failure reasons |")
    ap("|----------|------|------|---------------------|")
    for t, b in sorted(by_type.items()):
        top = "; ".join(f"{r} ×{n}" for r, n in sorted(b['reasons'].items(), key=lambda x: -x[1])[:3]) or "—"
        ap(f"| {t} | {b['pass']} | {b['fail']} | {top} |")
    ap("")

    # ---- Coverage ----
    ap("## Coverage: files on disk vs tested")
    ap("")
    tested = defaultdict(set)
    for d in all_docs:
        tested[d['user']].add(d['file'])
    ap("| User | On disk | Tested | Untested files |")
    ap("|------|---------|--------|----------------|")
    for user, files in disk.items():
        t = tested.get(user, set())
        untested = [f for f in files if f not in t]
        ap(f"| {user} | {len(files)} | {len(t)} | "
           f"{', '.join(f'`{u}`' for u in untested) if untested else '—'} |")
    ap("")

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('logs', nargs='+', help='Log file(s) to parse')
    ap.add_argument('--out', default=None, help='Output markdown path')
    ap.add_argument('--base-folder', default='scripts/test_data', help='Test data folder')
    args = ap.parse_args()

    all_docs, summaries, totals = [], {}, {}
    for log_path in args.logs:
        docs, summ, tot = parse_log(Path(log_path))
        all_docs.extend(docs)
        summaries.update(summ)
        totals.update(tot)

    disk = scan_disk(Path(args.base_folder))
    report = build_report(all_docs, summaries, totals, disk, args.logs, 0)

    out = Path(args.out) if args.out else Path(f"scripts/test_reports/report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding='utf-8')
    print(f"Report written: {out}")
    print(f"Docs parsed: {len(all_docs)} | Users: {len(disk)}")

    # Concise console table
    print("\nPer-type results:")
    by_type = defaultdict(lambda: [0, 0])
    for d in all_docs:
        by_type[d['type']][0 if d['result'] == 'PASS' else 1] += 1
    for t, (p, f) in sorted(by_type.items()):
        print(f"  {t:15s} pass={p:2d} fail={f:2d}")


if __name__ == '__main__':
    sys.exit(main())
