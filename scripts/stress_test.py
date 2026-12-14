#!/usr/bin/env python3
"""
Parallel Stress Test Runner for test_verification.py

Runs the existing verification harness as N concurrent processes (one user per
process), captures per-user logs, and aggregates per-stage timing statistics
across all logs into a markdown + JSON summary.

What it measures:
- Per-stage (selfie/passport/bank/...) latency: mean, p50, p90, p95, max
- Per-user wall-clock time and process status (exit code / timeout)
- Overall throughput: users/min and docs/min
- Environment health during the run: system load, LLM endpoint reachability

What it does NOT measure:
- API-level behaviour (signing, job queue, peer replication). This runner
  drives the service layer in-process, exactly like the sequential harness.

Usage:
    # 4 concurrent users, full pipeline (the main stress scenario)
    poetry run python scripts/stress_test.py --mode full --concurrency 4

    # Sequential baseline to compare against (1 user at a time)
    poetry run python scripts/stress_test.py --mode full --concurrency 1

    # More samples than the 14 test users allow: repeat the user set
    poetry run python scripts/stress_test.py --mode passport -c 8 --rounds 2

    # Compare a stress run against a previous run's summary.json
    poetry run python scripts/stress_test.py --mode full -c 4 \
        --compare scripts/stress_runs/<baseline_dir>

    # Re-aggregate an existing run directory (no processes launched)
    poetry run python scripts/stress_test.py --parse-only scripts/stress_runs/<dir>

Output:
    scripts/stress_runs/<timestamp>_c<N>_<mode>/    (override with --out-dir)
        r<round>_<user>.log     one harness log per user per round
        summary.md              human-readable stress report
        summary.json            machine-readable (for --compare later)

Caveats:
- Each harness process loads its own copy of the ML models (DeepFace,
  PhotoHolmes, FinBERT, ...). Memory and GPU usage multiply with concurrency —
  OOM at high -c is a finding, not a bug in this script.
- The vision LLM endpoint (LLM_API_URL) is shared by all processes; a single
  Ollama instance behind one SSH tunnel will serialize and may become the
  bottleneck (watch the LLM downtime column in the report).
- Run through poetry so child processes get the venv interpreter.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS = REPO_ROOT / "scripts" / "test_verification.py"

# ---------------------------------------------------------------------------
# Log parsing (regexes mirror scripts/generate_test_report.py)
# ---------------------------------------------------------------------------

HEADER_RE = re.compile(r'^(Processing|Testing) (?!(?:Time|Mode|User)\b)([A-Za-z ]+?): (.+?)\s*$')
MISC_HEADER_RE = re.compile(r'^File: (.+?)\s*$')
MISC_TIME_RE = re.compile(r'^Time: ([\d.]+)s')
RESULT_RE = re.compile(r'^Result: (✓ PASSED|✗ FAILED|PASS|FAIL)\b')
TIME_RE = re.compile(r'^Processing Time: ([\d.]+)s')
ERROR_RE = re.compile(r'^(?:  )?(?:Validation )?Error: (.+)$')

TYPE_NORMALIZE = {
    'Selfie': 'selfie',
    'Passport': 'passport',
    'Bank Statement': 'bank_statement',
    'ID Card': 'id_card',
    'PAN Card': 'pan_card',
    'Auto Document': 'auto',
}

LOG_FILENAME_RE = re.compile(r'^r(\d+)_([^/]+)\.log$')

STAGE_ORDER = ['selfie', 'passport', 'bank_statement', 'id_card', 'pan_card', 'auto', 'other']


def rel_path(path: Path) -> str:
    """Repo-relative display path, falling back to absolute for outside paths."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# .env loading (hand-rolled so the runner has zero non-stdlib imports)
# ---------------------------------------------------------------------------

def load_env(path: Path) -> dict:
    env = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[len('export '):]
        if '=' not in line:
            continue
        key, _, value = line.partition('=')
        value = value.strip().strip('"').strip("'")
        env[key.strip()] = value
    return env


# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------

def preflight(env: dict, folder: Path) -> list:
    """Non-fatal environment checks. Returns list of (level, message)."""
    findings = []

    # 1. Vision LLM endpoint reachable and serving the configured model
    api_url = env.get('LLM_API_URL', '').strip()
    if not api_url:
        findings.append(('ERROR',
            'LLM_API_URL is empty — instance runs in SHADOW-ONLY mode '
            '(no local extraction). A stress run now measures almost nothing.'))
    else:
        base = api_url.rstrip('/')
        if base.endswith('/v1'):
            base = base[:-3]
        models = None
        try:
            req = urllib.request.Request(base + '/api/tags', method='GET')
            with urllib.request.urlopen(req, timeout=3) as resp:
                models = [m.get('name', '') for m in json.loads(resp.read()).get('models', [])]
        except (urllib.error.URLError, OSError, ValueError) as e:
            findings.append(('ERROR', f'LLM endpoint unreachable: {base} ({e}). '
                                      'All extraction-dependent stages will fail.'))
        if models is not None:
            model = env.get('LLM_MODEL') or env.get('LLM_VISION_MODEL') or ''
            if model and model not in models:
                findings.append(('WARN', f'LLM_MODEL "{model}" not in served models {models}.'))
            else:
                findings.append(('INFO', f'LLM endpoint OK: {base} (model {model or "unknown"}).'))

    # 2. Test data present
    if not folder.is_dir():
        findings.append(('ERROR', f'Test data folder missing: {folder}'))
    else:
        users = [d.name for d in folder.iterdir() if d.is_dir()]
        if not users:
            findings.append(('ERROR', f'No user folders in {folder}'))
        else:
            findings.append(('INFO', f'Test data OK: {len(users)} user folders in {folder}.'))

    # 3. MySQL banks table populated (bank statements need the SWIFT lookup)
    try:
        import mysql.connector
        conn = mysql.connector.connect(
            host=env.get('DB_HOST', 'localhost'),
            port=int(env.get('DB_PORT', '3306')),
            user=env.get('DB_USER', 'osint_user'),
            password=env.get('DB_PASSWORD', ''),
            database=env.get('DB_NAME', 'osint_db1'),
            connection_timeout=5,
        )
        try:
            cur = conn.cursor()
            cur.execute('SELECT COUNT(*) FROM banks')
            (n,) = cur.fetchone()
            if n < 70:
                findings.append(('WARN', f'MySQL banks table has only {n} rows (~74 expected) — '
                                          'bank statements will fail SWIFT lookup. See TESTING_GUIDE.md 1.3.'))
            else:
                findings.append(('INFO', f'MySQL OK: banks table has {n} rows.'))
        finally:
            conn.close()
    except Exception as e:
        findings.append(('WARN', f'MySQL check skipped/failed: {e}'))

    return findings


# ---------------------------------------------------------------------------
# Harness execution
# ---------------------------------------------------------------------------

def discover_users(folder: Path, users_filter=None):
    users = sorted(d.name for d in folder.iterdir() if d.is_dir())
    if users_filter:
        missing = [u for u in users_filter if u not in users]
        if missing:
            print(f'Warning: requested users not found in {folder}: {", ".join(missing)}')
        users = [u for u in users if u in users_filter] or list(users_filter)
    return users


def build_harness_cmd(args, user: str):
    cmd = [sys.executable, str(HARNESS),
           '--mode', args.mode, '--user', user, '--folder', args.folder]
    if args.skip_photoholmes:
        cmd.append('--skip-photoholmes')
    if args.skip_face:
        cmd.append('--skip-face')
    if args.detailed:
        cmd.append('--detailed')
    if args.extractor:
        cmd += ['--extractor', args.extractor]
    if args.extra_args:
        cmd += shlex.split(args.extra_args)
    return cmd


class Monitor:
    """Background sampler: system load + LLM endpoint reachability."""

    def __init__(self, llm_base: str, interval_load=5.0, interval_llm=15.0):
        self.llm_base = llm_base
        self.interval_load = interval_load
        self.interval_llm = interval_llm
        self.load_samples = []
        self.llm_down_intervals = []   # [(start_epoch, end_epoch), ...]
        self._llm_up = None
        self._llm_down_since = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _check_llm(self) -> bool:
        if not self.llm_base:
            return True  # nothing to check
        try:
            req = urllib.request.Request(self.llm_base + '/api/tags', method='GET')
            with urllib.request.urlopen(req, timeout=3):
                return True
        except OSError:
            return False

    def _run(self):
        next_load = next_llm = time.time()
        while not self._stop.is_set():
            now = time.time()
            if now >= next_load:
                try:
                    self.load_samples.append((now, os.getloadavg()[0]))
                except OSError:
                    pass
                next_load = now + self.interval_load
            if now >= next_llm:
                up = self._check_llm()
                if self._llm_up is not None and up != self._llm_up:
                    if up:
                        self.llm_down_intervals.append((self._llm_down_since, now))
                        self._llm_down_since = None
                    else:
                        self._llm_down_since = now
                self._llm_up = up
                next_llm = now + self.interval_llm
            self._stop.wait(0.5)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)
        if self._llm_up is False and self._llm_down_since is not None:
            self.llm_down_intervals.append((self._llm_down_since, time.time()))

    @property
    def max_load(self):
        return max((v for _, v in self.load_samples), default=None)

    @property
    def llm_downtime_seconds(self):
        return sum(end - start for start, end in self.llm_down_intervals
                   if start is not None and end is not None)


def run_all(args, work_items, run_dir: Path):
    """Execute harness processes. Returns per-process records."""
    records = []
    launch_lock = threading.Lock()
    launch_count = 0

    def run_one(item):
        nonlocal launch_count
        round_no, user, ordinal = item
        # Stagger only the initial ramp so model loads don't collide exactly
        with launch_lock:
            idx = launch_count
            launch_count += 1
        delay = args.stagger * min(idx, args.concurrency - 1) if args.stagger else 0
        if delay:
            time.sleep(delay)

        log_path = run_dir / f'r{round_no}_{user}.log'
        cmd = build_harness_cmd(args, user)
        started = time.time()
        timed_out = False
        rc = None
        with open(log_path, 'w', encoding='utf-8') as fh:
            try:
                proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                      cwd=str(REPO_ROOT), timeout=args.timeout)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                rc = 'timeout'
        ended = time.time()
        rec = {
            'user': user, 'round': round_no, 'ordinal': ordinal,
            'log': rel_path(log_path),
            'exit_code': rc, 'timed_out': timed_out,
            'started': started, 'ended': ended,
            'wall_seconds': round(ended - started, 1),
        }
        records.append(rec)
        flag = 'TIMEOUT' if timed_out else f'rc={rc}'
        print(f'  [{len(records)}/{len(work_items)}] {user} (r{round_no}) '
              f'{rec["wall_seconds"]}s {flag}')
        return rec

    print(f'\nLaunching {len(work_items)} harness processes '
          f'(concurrency={args.concurrency}, timeout={args.timeout}s)...\n')
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(run_one, work_items))

    return records


# ---------------------------------------------------------------------------
# Log parsing
# ---------------------------------------------------------------------------

def parse_log(path: Path, user: str, round_no: int):
    """Parse one harness log into per-document records."""
    docs = []
    cur_doc = None

    def close_doc():
        nonlocal cur_doc
        if cur_doc is not None:
            key = (cur_doc['file'])
            if not any(d['file'] == key and d['user'] == user and d['round'] == round_no for d in docs):
                docs.append(cur_doc)
            cur_doc = None

    in_summary = False
    text = path.read_text(encoding='utf-8', errors='replace')
    for line in text.splitlines():
        if 'FULL VERIFICATION RESULTS' in line:
            in_summary = True
        if in_summary:
            continue
        m = HEADER_RE.match(line)
        if m:
            close_doc()
            doc_type = TYPE_NORMALIZE.get(m.group(2).strip(), m.group(2).strip().lower().replace(' ', '_'))
            cur_doc = {'user': user, 'round': round_no, 'type': doc_type,
                       'file': m.group(3).strip(), 'success': None,
                       'elapsed': None, 'error': None}
            continue
        m = MISC_HEADER_RE.match(line)
        if m:
            close_doc()
            cur_doc = {'user': user, 'round': round_no, 'type': 'auto',
                       'file': m.group(1).strip(), 'success': None,
                       'elapsed': None, 'error': None}
            continue
        if cur_doc is None:
            continue
        m = RESULT_RE.match(line)
        if m:
            cur_doc['success'] = 'PASSED' in m.group(1) or m.group(1) == 'PASS'
            continue
        m = TIME_RE.match(line)
        if m:
            cur_doc['elapsed'] = float(m.group(1))
            continue
        m = MISC_TIME_RE.match(line)
        if m and cur_doc['elapsed'] is None:
            cur_doc['elapsed'] = float(m.group(1))
            continue
        m = ERROR_RE.match(line)
        if m and cur_doc['error'] is None:
            cur_doc['error'] = m.group(1).strip()
    close_doc()
    return docs


def parse_run_dir(run_dir: Path):
    """Parse every r<N>_<user>.log in a run directory."""
    docs, procs = [], []
    for log in sorted(run_dir.glob('r*_*.log')):
        m = LOG_FILENAME_RE.match(log.name)
        if not m:
            continue
        round_no, user = int(m.group(1)), m.group(2)
        procs.append((user, round_no, log))
        docs.extend(parse_log(log, user, round_no))
    return docs, procs


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def percentile(values, p):
    """Nearest-rank percentile of an unsorted list."""
    if not values:
        return None
    s = sorted(values)
        # nearest-rank: ceil(p/100 * n), 1-indexed
    rank = max(1, min(len(s), -(-p * len(s) // 100)))
    return s[rank - 1]


def fmt(v, suffix='s'):
    return f'{v:.1f}{suffix}' if v is not None else '—'


def aggregate(docs, records, wall_seconds, config):
    stages = {}
    for d in docs:
        s = stages.setdefault(d['type'], {'n': 0, 'pass': 0, 'fail': 0, 'unknown': 0,
                                          'times': [], 'errors': {}})
        s['n'] += 1
        if d['success'] is True:
            s['pass'] += 1
        elif d['success'] is False:
            s['fail'] += 1
        else:
            s['unknown'] += 1
        if d['elapsed'] is not None:
            s['times'].append(d['elapsed'])
        if d['success'] is False and d['error']:
            s['errors'][d['error']] = s['errors'].get(d['error'], 0) + 1

    stage_stats = {}
    for name, s in stages.items():
        t = s['times']
        stage_stats[name] = {
            'n': s['n'], 'pass': s['pass'], 'fail': s['fail'], 'unknown': s['unknown'],
            'mean': round(sum(t) / len(t), 2) if t else None,
            'p50': round(percentile(t, 50), 2) if t else None,
            'p90': round(percentile(t, 90), 2) if t else None,
            'p95': round(percentile(t, 95), 2) if t else None,
            'max': round(max(t), 2) if t else None,
            'total_stage_seconds': round(sum(t), 1) if t else 0,
            'errors': s['errors'],
        }

    total_docs = len(docs)
    passed = sum(1 for d in docs if d['success'] is True)
    failed = sum(1 for d in docs if d['success'] is False)
    proc_failures = [r for r in records
                     if r.get('exit_code') not in (0, None, '?')]

    return {
        'config': config,
        'wall_seconds': wall_seconds,
        'totals': {
            'users_run': len(records),
            'docs_total': total_docs,
            'docs_passed': passed,
            'docs_failed': failed,
            'docs_unknown_status': total_docs - passed - failed,
            'docs_per_min': round(total_docs / (wall_seconds / 60), 1) if wall_seconds else None,
            'users_per_min': round(len(records) / (wall_seconds / 60), 2) if wall_seconds else None,
            'process_failures': len(proc_failures),
        },
        'stages': stage_stats,
        'processes': records,
    }


def write_json(summary, path: Path):
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')


def write_markdown(summary, path: Path, compare=None):
    c = summary['config']
    t = summary['totals']
    lines = []
    add = lines.append

    add('# Stress Test Report')
    add('')
    add(f'- **Date:** {c["started"]}  ')
    add(f'- **Mode:** {c["mode"]} | **Concurrency:** {c["concurrency"]} | '
        f'**Rounds:** {c["rounds"]} | **Users/round:** {c["users"]}  ')
    add(f'- **Flags:** skip-photoholmes={c["skip_photoholmes"]}, skip-face={c["skip_face"]}, '
        f'extractor={c["extractor"]}, stagger={c["stagger"]}s, timeout={c["timeout"]}s  ')
    add(f'- **Git:** {c["git_rev"]}  ')
    add(f'- **Wall clock:** {fmt(summary["wall_seconds"])}  ')
    add(f'- **Throughput:** {t["users_per_min"]} users/min, {t["docs_per_min"]} docs/min')
    add('')
    add('> Each concurrent process loads its own copy of the ML models — compare '
        'stage p50/p95 against a `-c 1` baseline run to see concurrency effects.')
    add('')

    add('## Per-stage latency')
    add('')
    add('| Stage | n | Pass | Fail | Mean | p50 | p90 | p95 | Max |')
    add('|-------|---|------|------|------|-----|-----|-----|-----|')
    def stage_key(name):
        return (STAGE_ORDER.index(name) if name in STAGE_ORDER else len(STAGE_ORDER), name)
    for name in sorted(summary['stages'], key=stage_key):
        s = summary['stages'][name]
        add(f'| {name} | {s["n"]} | {s["pass"]} | {s["fail"]} | {fmt(s["mean"])} | '
            f'{fmt(s["p50"])} | {fmt(s["p90"])} | {fmt(s["p95"])} | {fmt(s["max"])} |')
    add('')

    add('## Per-process wall time')
    add('')
    add('| User | Round | Wall (s) | Exit | Log |')
    add('|------|-------|----------|------|-----|')
    for r in sorted(summary['processes'], key=lambda r: (r.get('round', 0), r['user'])):
        add(f'| {r["user"]} | r{r.get("round", "?")} | {fmt(r.get("wall_seconds"))} | '
            f'{r.get("exit_code", "?")}{" (TIMEOUT)" if r.get("timed_out") else ""} | `{r["log"]}` |')
    add('')

    fails = {n: s for n, s in summary['stages'].items() if s['errors']}
    add('## Failure reasons')
    add('')
    if not fails:
        add('(no recorded document failures)')
    for name, s in fails.items():
        add(f'**{name}** ({s["fail"]} failed):')
        for err, count in sorted(s['errors'].items(), key=lambda kv: -kv[1])[:5]:
            add(f'- {count}× {err[:160]}')
        if len(s['errors']) > 5:
            add(f'- … and {len(s["errors"]) - 5} more distinct errors')
        add('')

    mon = summary.get('monitor') or {}
    if mon:
        add('## Environment during run')
        add('')
        if mon.get('max_load') is not None:
            add(f'- Max system load (5s samples): {mon["max_load"]:.2f}')
        dt = mon.get('llm_downtime_seconds')
        ivs = mon.get('llm_down_intervals') or []
        if dt is not None:
            add(f'- LLM endpoint downtime: {dt:.0f}s across {len(ivs)} interval(s)')
            for start, end in ivs[:5]:
                add(f'  - {datetime.fromtimestamp(start).strftime("%H:%M:%S")} → '
                    f'{datetime.fromtimestamp(end).strftime("%H:%M:%S")}')
        add('')

    if compare:
        add('## Comparison vs baseline')
        add('')
        ct = compare.get('totals', {})
        add(f'| Metric | Baseline (c={compare["config"]["concurrency"]}) | This run (c={c["concurrency"]}) |')
        add('|--------|-------------------|------------------|')
        add(f'| Wall clock | {fmt(compare.get("wall_seconds"))} | {fmt(summary["wall_seconds"])} |')
        add(f'| Docs/min | {ct.get("docs_per_min", "—")} | {t["docs_per_min"]} |')
        add(f'| Docs failed | {ct.get("docs_failed", "—")} | {t["docs_failed"]} |')
        for name in sorted(summary['stages'], key=stage_key):
            base_stage = compare.get('stages', {}).get(name)
            if not base_stage:
                continue
            add(f'| {name} p50 | {fmt(base_stage.get("p50"))} | {fmt(summary["stages"][name]["p50"])} |')
            add(f'| {name} p95 | {fmt(base_stage.get("p95"))} | {fmt(summary["stages"][name]["p95"])} |')
        add('')

    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def print_digest(summary):
    t = summary['totals']
    print('\n' + '=' * 72)
    print('STRESS RUN DIGEST')
    print('=' * 72)
    print(f'Wall: {fmt(summary["wall_seconds"])} | '
          f'{t["users_run"]} user-runs | {t["docs_total"]} docs '
          f'({t["docs_passed"]} pass / {t["docs_failed"]} fail) | '
          f'{t["docs_per_min"]} docs/min')
    for name in STAGE_ORDER:
        s = summary['stages'].get(name)
        if s:
            print(f'  {name:<15} n={s["n"]:<3} p50={fmt(s["p50"]):<8} p95={fmt(s["p95"]):<8} '
                  f'max={fmt(s["max"]):<9} fail={s["fail"]}')
    if t['process_failures']:
        print(f'WARNING: {t["process_failures"]} process(es) failed or timed out — '
              f'see Per-process table in summary.md')
    print('=' * 72)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Parallel stress runner for scripts/test_verification.py',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--mode', '-m', default='full',
                        choices=['full', 'passport', 'bank', 'pan_card', 'auto'],
                        help='Harness mode passed through to test_verification.py')
    parser.add_argument('--concurrency', '-c', type=int, default=4,
                        help='Max simultaneous harness processes')
    parser.add_argument('--rounds', '-r', type=int, default=1,
                        help='Repeat the whole user set this many times (more samples)')
    parser.add_argument('--users', '-u', nargs='+',
                        help='Restrict to these users (default: all in --folder)')
    parser.add_argument('--folder', '-f', default='scripts/test_data',
                        help='Test-data folder (passed to the harness)')
    parser.add_argument('--timeout', type=int, default=2700,
                        help='Per-process timeout in seconds')
    parser.add_argument('--stagger', type=float, default=5.0,
                        help='Seconds between initial process launches (model-load ramp)')
    parser.add_argument('--skip-photoholmes', action='store_true',
                        help='Pass --skip-photoholmes to the harness')
    parser.add_argument('--skip-face', action='store_true',
                        help='Pass --skip-face to the harness')
    parser.add_argument('--extractor', '-e', default=None, choices=['default', 'spatial'],
                        help='Bank statement extractor (passed to the harness)')
    parser.add_argument('--detailed', '-d', action='store_true',
                        help='Pass --detailed to the harness')
    parser.add_argument('--extra-args', default='',
                        help='Extra args passed verbatim to the harness (shlex-split)')
    parser.add_argument('--out-dir', default=None,
                        help='Run output directory (default: scripts/stress_runs/<timestamp>_cN_mode)')
    parser.add_argument('--compare', default=None, metavar='BASELINE_DIR',
                        help='Previous run directory containing summary.json to compare against')
    parser.add_argument('--parse-only', default=None, metavar='RUN_DIR',
                        help='Re-aggregate an existing run directory; no processes launched')
    parser.add_argument('--skip-preflight', action='store_true',
                        help='Do not run environment checks')
    parser.add_argument('--strict-preflight', action='store_true',
                        help='Abort if any preflight ERROR/WARN fires')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print the execution plan (preflight still runs); launch nothing')
    args = parser.parse_args()

    env = load_env(REPO_ROOT / '.env')

    # -- parse-only: re-aggregate an existing run --------------------------------
    if args.parse_only:
        run_dir = Path(args.parse_only)
        docs, procs = parse_run_dir(run_dir)
        old = {}
        try:
            old = json.loads((run_dir / 'summary.json').read_text())
        except (OSError, ValueError):
            pass
        records = old.get('processes') or [
            {'user': u, 'round': r, 'log': rel_path(p),
             'exit_code': '?', 'timed_out': False, 'wall_seconds': None}
            for u, r, p in procs
        ]
        wall = old.get('wall_seconds')
        config = old.get('config') or {'mode': '?', 'concurrency': '?', 'rounds': '?',
                                        'users': '?', 'skip_photoholmes': False,
                                        'skip_face': False, 'extractor': None,
                                        'stagger': None, 'timeout': None,
                                        'started': '?', 'git_rev': '?'}
        summary = aggregate(docs, records, wall, config)
        summary['monitor'] = old.get('monitor')
        write_json(summary, run_dir / 'summary.json')
        write_markdown(summary, run_dir / 'summary.md')
        print_digest(summary)
        print(f'\nRe-aggregated {run_dir}')
        return 0

    # -- pre-flight --------------------------------------------------------------
    folder = Path(args.folder)
    if not args.skip_preflight:
        print('Pre-flight checks:')
        errors = 0
        for level, msg in preflight(env, folder):
            print(f'  [{level}] {msg}')
            if level in ('ERROR', 'WARN'):
                errors += 1
        if errors and args.strict_preflight:
            print('\nAborting: --strict-preflight and preflight found problems.')
            return 2
        print('')

    # -- plan --------------------------------------------------------------------
    users = discover_users(folder, args.users)
    if not users:
        print(f'No user folders found in {folder}')
        return 2
    work_items = [(r, u, r * len(users) + i)
                  for r in range(1, args.rounds + 1)
                  for i, u in enumerate(users)]

    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    run_dir = Path(args.out_dir) if args.out_dir else \
        REPO_ROOT / 'scripts' / 'stress_runs' / f'{stamp}_c{args.concurrency}_{args.mode}'

    try:
        git_rev = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'],
                                 cwd=str(REPO_ROOT), capture_output=True,
                                 text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        git_rev = 'unknown'

    config = {
        'mode': args.mode, 'concurrency': args.concurrency, 'rounds': args.rounds,
        'users': users, 'skip_photoholmes': args.skip_photoholmes,
        'skip_face': args.skip_face, 'extractor': args.extractor,
        'stagger': args.stagger, 'timeout': args.timeout,
        'started': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'git_rev': git_rev,
        'run_dir': rel_path(run_dir),
    }

    print(f'Plan: {args.rounds} round(s) × {len(users)} user(s) = {len(work_items)} runs, '
          f'{args.concurrency} at a time')
    print(f'Logs + summary → {rel_path(run_dir)}/')

    if args.dry_run:
        for r, u, _ in work_items:
            print(f'  r{r} {u}: {" ".join(build_harness_cmd(args, u)[2:])}')
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)

    # -- execute -----------------------------------------------------------------
    api_url = env.get('LLM_API_URL', '').rstrip('/')
    llm_base = api_url[:-3] if api_url.endswith('/v1') else api_url

    monitor = Monitor(llm_base)
    monitor.start()
    t0 = time.time()
    try:
        records = run_all(args, work_items, run_dir)
    finally:
        monitor.stop()
        elapsed = time.time() - t0

    # -- aggregate ---------------------------------------------------------------
    docs = []
    for rec in records:
        log = REPO_ROOT / rec['log']
        if log.exists():
            docs.extend(parse_log(log, rec['user'], rec['round']))

    summary = aggregate(docs, records, round(elapsed, 1), config)
    summary['monitor'] = {
        'max_load': monitor.max_load,
        'llm_downtime_seconds': round(monitor.llm_downtime_seconds, 1),
        'llm_down_intervals': [
            [datetime.fromtimestamp(s, tz=timezone.utc).isoformat(timespec='seconds'),
             datetime.fromtimestamp(e, tz=timezone.utc).isoformat(timespec='seconds')]
            for s, e in monitor.llm_down_intervals if s is not None and e is not None
        ],
    }
    write_json(summary, run_dir / 'summary.json')

    compare_data = None
    if args.compare:
        try:
            compare_data = json.loads((Path(args.compare) / 'summary.json').read_text())
        except (OSError, ValueError) as e:
            print(f'Warning: could not load baseline {args.compare}: {e}')

    write_markdown(summary, run_dir / 'summary.md', compare=compare_data)
    print_digest(summary)

    logs_arg = ' '.join(str((run_dir / p.name)) for p in sorted(run_dir.glob('r*_*.log')))
    print(f'\nQualitative report (pass/fail detail):\n'
          f'  poetry run python scripts/generate_test_report.py {logs_arg} '
          f'--out scripts/test_reports/stress_{run_dir.name}.md')

    failed_procs = sum(1 for r in records if r['exit_code'] != 0)
    return 1 if failed_procs else 0


if __name__ == '__main__':
    sys.exit(main())
