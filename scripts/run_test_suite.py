#!/usr/bin/env python3
"""
Run the full ni6 test-case suite defined in the "Ni6 test report" sheet.

Each test case TC-NNN maps to a test-data folder user_NNN under
scripts/test_data (naming: user_015..user_099 for TC-015..099,
user_0100..user_0167 for TC-100..167). Mode is derived from the sheet
sections:

  TC-015            full   (selfie scenario, full document set)
  TC-016..TC-035    passport
  TC-036..TC-086    bank
  TC-087..TC-167    full   (selfie + passport + bank combos / cross-checks)

TC-001..TC-014 (standalone selfie cases) have no campaign data and are
reported as NO_DATA.

For every runnable TC the harness (scripts/test_verification.py) is invoked
once with --user <folder>; output is captured per TC under scripts/test_logs/.
Verdicts are parsed from the harness summary blocks. One JSON state file per
TC under scripts/test_logs/state/ makes the run resumable and crash-safe.

Usage (from repo root, inside the poetry env):
    poetry run python scripts/run_test_suite.py [--workers 2] [--tc TC-036 ...]
    poetry run python scripts/run_test_suite.py --report-only   # rebuild report
"""

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
SHEET = SCRIPTS / "ni6_user_test.csv"
LOG_DIR = SCRIPTS / "test_logs"
STATE_DIR = LOG_DIR / "state"
HARNESS = SCRIPTS / "test_verification.py"
DATA = SCRIPTS / "test_data"
PER_TC_TIMEOUT = 900  # seconds

SHEET_COLS = ["Test Case ID", "Test Scenario", "Expected", "Actual",
              "Confidence", "Remark (Tester)", "Reason (System)"]


def user_dir(n: int) -> str:
    return f"user_{n:03d}" if n < 100 else f"user_0{n}"


def mode_for(n: int) -> str:
    if 1 <= n <= 14:
        return "selfie"
    if n == 15 or 87 <= n <= 167:
        return "full"
    if 16 <= n <= 35:
        return "passport"
    if 36 <= n <= 86:
        return "bank"
    return None


def default_reference_date_for(n: int) -> str:
    """Return campaign reference date so historical statement/expiry dates stay reproducible."""
    if 36 <= n <= 86:
        return "2026-09-15"
    if n == 15 or 87 <= n <= 167:
        return "2026-10-05"
    if 16 <= n <= 35:
        return "2026-09-15"
    return ""


def load_sheet():
    """Return (rows, cases) — raw CSV rows and {tc_id: {scenario, expected,...}}."""
    import csv
    with open(SHEET, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    cases = {}
    for r in rows:
        if r and re.fullmatch(r"TC-\d{3}", r[0].strip()):
            tid = r[0].strip()
            cases[tid] = {
                "scenario": (r[1].strip() if len(r) > 1 else ""),
                "expected": (r[2].strip() if len(r) > 2 else ""),
                "actual_sheet": (r[3].strip() if len(r) > 3 else ""),
            }
    return rows, cases


# ---------------------------------------------------------------
# Log parsing
# ---------------------------------------------------------------

DOC_STATUS_RE = re.compile(r"(\w[\w ]*?): ([✓✗])")
CROSS_RE = re.compile(r"^\s+(Face Match|.*Name Match(?: \(Bank\))?): (✓ PASSED|✗ FAILED)(?: \(([\d.]+)%\))?")
SUMMARY_ROW_RE = re.compile(rf"^(user_\S+)\s+\S.*?(✓ PASS|✗ FAIL)")
VALIDATION_ERR_RE = re.compile(r"^\s*(?:Validation )?Error: (.+)$")
FACE_CONF_RE = re.compile(r"Face match: passport ↔ selfie confidence=([\d.]+)%")
RESULT_RE = re.compile(r"^Result: (✓ PASSED|✗ FAILED)")


def parse_full_mode(log: str, folder: str):
    """Parse a full-mode log for one user. Returns verdict, details."""
    docs, crosses = [], []
    in_user_block = False
    errors, face_confs = [], []

    for line in log.splitlines():
        if line.startswith(f"USER: {folder}"):
            in_user_block = True
            continue
        if in_user_block and line.startswith("─"):
            continue
        if in_user_block:
            if line.startswith("Documents: "):
                for name, mark in DOC_STATUS_RE.findall(line[len("Documents: "):]):
                    docs.append((name.strip(), mark == "✓"))
            m = CROSS_RE.match(line)
            if m:
                crosses.append((m.group(1), "PASSED" in m.group(2),
                                m.group(3) or ""))
            if line.startswith("SUMMARY"):
                break
        em = VALIDATION_ERR_RE.match(line.rstrip())
        if em:
            errors.append(em.group(1))
        fm = FACE_CONF_RE.search(line)
        if fm:
            face_confs.append(fm.group(1))

    if not docs:
        return None  # summary block not found -> treat as error

    passed = all(ok for _, ok in docs) and all(ok for _, ok, _ in crosses)
    reasons = [f"{n} failed" for n, ok in docs if not ok]
    reasons += [f"{n} cross-check failed{(' (' + c + '%)') if c else ''}"
                for n, ok, c in crosses if not ok]
    if errors:
        reason = errors[0][:300]
    elif reasons:
        reason = "; ".join(reasons)[:300]
    else:
        reason = "All documents and cross-checks passed"
    return {
        "verdict": "Pass" if passed else "Fail",
        "docs": [f"{n}:{'✓' if ok else '✗'}" for n, ok in docs],
        "cross_checks": [f"{n}:{'✓' if ok else '✗'}{('(' + c + '%)') if c else ''}"
                         for n, ok, c in crosses],
        "face_confidence": face_confs[-1] if face_confs else "",
        "reason": reason,
        "errors": errors[:3],
    }


MODE_MARKERS = {
    "selfie": "SELFIE MODE RESULTS",
    "passport": "PASSPORT MODE RESULTS",
    "bank": "BANK STATEMENT MODE RESULTS",
}


def parse_doc_mode(log: str, mode: str):
    """Parse passport/bank-mode log. Verdict from the results table rows."""
    marker = MODE_MARKERS[mode]
    rows = []
    if marker in log:
        table = log.split(marker, 1)[1]
        for line in table.splitlines():
            m = SUMMARY_ROW_RE.match(line.strip())
            if m:
                rows.append(m.group(2) == "✓ PASS")
    # Fallback / corroboration: inline Result: lines
    inline = [m == "✓ PASSED" for m in RESULT_RE.findall(log)]
    if not rows:
        rows = inline
    if not rows:
        return None
    errors = []
    for line in log.splitlines():
        m = VALIDATION_ERR_RE.match(line.rstrip())
        if m:
            errors.append(m.group(1))
    passed = all(rows)
    return {
        "verdict": "Pass" if passed else "Fail",
        "docs": [f"{'✓' if r else '✗'}" for r in rows],
        "cross_checks": [],
        "reason": ("All documents passed" if passed
                   else (errors[0][:300] if errors else "Document validation failed")),
        "errors": errors[:3],
    }


# ---------------------------------------------------------------
# Execution
# ---------------------------------------------------------------

def run_one(tc_num: int, mode: str, folder: str, ref_date_override: str = None):
    tid = f"TC-{tc_num:03d}"
    log_path = LOG_DIR / f"{tid}_{folder}.log"
    t0 = time.time()
    ref_date = ref_date_override if ref_date_override is not None else default_reference_date_for(tc_num)
    cmd = [sys.executable, str(HARNESS), "--mode", mode, "--user", folder]
    if ref_date:
        cmd.extend(["--reference-date", ref_date])
    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO, capture_output=True, text=True, timeout=PER_TC_TIMEOUT,
        )
        log = proc.stdout + "\n" + proc.stderr
        elapsed = round(time.time() - t0, 1)
        log_path.write_text(log, encoding="utf-8")

        parsed = parse_full_mode(log, folder) if mode == "full" else parse_doc_mode(log, mode)
        if "Vision LLM call failed: All connection attempts failed" in log or "Database connection failed" in log:
            state = {
                "verdict": "ERROR",
                "reason": "Ollama or MySQL unreachable during test execution (connection refused)",
                "elapsed": elapsed,
                "log": log_path.name,
            }
        elif parsed is None:
            state = {"verdict": "ERROR", "reason": "could not parse harness summary",
                     "elapsed": elapsed, "log": log_path.name}
        else:
            parsed.update({"elapsed": elapsed, "log": log_path.name, "mode": mode})
            state = parsed
    except subprocess.TimeoutExpired:
        state = {"verdict": "ERROR", "reason": f"timeout after {PER_TC_TIMEOUT}s",
                 "elapsed": round(time.time() - t0, 1),
                 "log": log_path.name if log_path.exists() else ""}
    except Exception as e:  # noqa: BLE001
        state = {"verdict": "ERROR", "reason": f"runner exception: {e}",
                 "elapsed": round(time.time() - t0, 1), "log": ""}
    (STATE_DIR / f"{tid}.json").write_text(json.dumps(state, indent=1))
    return tid, state


def plan(cases, only=None, no_data_note=True):
    """Build the execution plan: [(tc_num, mode, folder_or_None), ...]."""
    plan_items = []
    for n in range(1, 168):
        tid = f"TC-{n:03d}"
        if only and tid not in only:
            continue
        m = mode_for(n)
        d = user_dir(n)
        if m is None:
            plan_items.append((n, None, d))
            continue
        if not (DATA / d).is_dir():
            plan_items.append((n, None, d))
        else:
            plan_items.append((n, m, d))
    return plan_items


def execute(workers: int, only=None, retry_errors=True, force=False, ref_date_override=None):
    _, cases = load_sheet()
    items = plan(cases, only)
    runnable = [(n, m, d) for n, m, d in items if m is not None]
    print(f"[suite] {len(items)} test cases, {len(runnable)} runnable, "
          f"{len(items) - len(runnable)} without data")

    todo = []
    for n, m, d in runnable:
        sp = STATE_DIR / f"TC-{n:03d}.json"
        if sp.exists() and not force:
            st = json.loads(sp.read_text())
            if st.get("verdict") == "ERROR" and retry_errors:
                todo.append((n, m, d))
            # else: already done, skip
        else:
            todo.append((n, m, d))

    print(f"[suite] {len(todo)} to run ({len(runnable) - len(todo)} already done)")
    if not todo:
        return
    t0 = time.time()
    done_count = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_one, n, m, d, ref_date_override): (n, m, d) for n, m, d in todo}
        for fut in as_completed(futs):
            n, m, d = futs[fut]
            tid, st = fut.result()
            done_count += 1
            print(f"[suite] {done_count}/{len(todo)} {tid} ({m}, {d}) -> "
                  f"{st['verdict']} ({st.get('elapsed', '?')}s) {st.get('reason', '')[:90]}",
                  flush=True)
    print(f"[suite] execution finished in {round(time.time() - t0)}s")


# ---------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------

def verdict_mark(v):
    return {"Pass": "✅ Pass", "Fail": "❌ Fail"}.get(v, "⚠️ " + str(v))


def build_report(out_md: Path, out_csv: Path):
    rows, cases = load_sheet()
    states = {}
    for p in sorted(STATE_DIR.glob("TC-*.json")):
        states[p.stem] = json.loads(p.read_text())

    lines = []
    counts = {"Pass": 0, "Fail": 0, "ERROR": 0, "NO_DATA": 0}
    match_counts = {"match": 0, "mismatch": 0, "no_expected": 0}
    mismatches, executed = [], []

    csv_out = []
    for r in rows:
        if not r or not re.fullmatch(r"TC-\d{3}", r[0].strip() if r else ""):
            csv_out.append(r + [""] * (len(SHEET_COLS) - len(r)))
            continue
        tid = r[0].strip()
        n = int(tid.split("-")[1])
        st = states.get(tid)
        scenario = cases[tid]["scenario"]
        expected = cases[tid]["expected"]
        actual, reason, conf, remark = "", "", "", r[5].strip() if len(r) > 5 else ""
        orig_reason = r[6].strip() if len(r) > 6 else ""

        if st is None:
            counts["NO_DATA"] += 1
            actual, reason = "N/A", "No test data folder or not executed"
        else:
            v = st["verdict"]
            counts[v] = counts.get(v, 0) + 1
            actual = verdict_mark(v)
            reason = st.get("reason", "")
            if st.get("mode") == "full" and st.get("face_confidence"):
                conf = f"face match {st['face_confidence']}%"
            executed.append((tid, scenario, expected, actual, st, reason))
            if expected:
                exp_pass = expected.lower() == "pass"
                act_pass = v == "Pass"
                if exp_pass == act_pass:
                    match_counts["match"] += 1
                else:
                    match_counts["mismatch"] += 1
                    mismatches.append((tid, scenario, expected, actual, reason))
            else:
                match_counts["no_expected"] += 1
        csv_out.append([tid, scenario, expected, actual, conf, remark,
                        reason if st is not None else orig_reason])

    # --- markdown ---
    total = sum(counts.values())
    lines.append("# Ni6 Verification Test Suite — Complete Report")
    lines.append("")
    lines.append(f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"- **Code:** git `{__import__('subprocess').run(['git','rev-parse','--short','HEAD'],capture_output=True,text=True,cwd=REPO).stdout.strip()}' (branch dev)")
    lines.append(f"- **Vision LLM:** qwen3.5:4b via Ollama (localhost:11434 tunnel → kristal box)")
    lines.append("- **Harness:** `scripts/test_verification.py` — one invocation per test case "
                 "(selfie mode for TC-001–014, passport mode for TC-016–035, bank mode for TC-036–086, full mode for TC-015 & TC-087–167)")
    lines.append("- **Test data:** `scripts/test_data/user_001` … `user_0167`")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Count |")
    lines.append("|---|---|")
    lines.append(f"| Test cases in sheet | {len(cases)} |")
    lines.append(f"| Executed | {len(executed)} |")
    lines.append(f"| Pass | {counts['Pass']} |")
    lines.append(f"| Fail | {counts['Fail']} |")
    lines.append(f"| Runner errors | {counts.get('ERROR', 0)} |")
    lines.append(f"| Not runnable (no data) | {counts['NO_DATA']} |")
    lines.append(f"| Match sheet expectation | {match_counts['match']} |")
    lines.append(f"| **Mismatch vs sheet expectation** | **{match_counts['mismatch']}** |")
    lines.append(f"| No expectation recorded in sheet | {match_counts['no_expected']} |")
    lines.append("")

    if mismatches:
        lines.append("## ⚠️ Mismatches vs sheet expectation")
        lines.append("")
        lines.append("| TC | Scenario | Expected | Actual (this run) | Reason |")
        lines.append("|---|---|---|---|---|")
        for tid, scen, exp, act, reason in mismatches:
            lines.append(f"| {tid} | {scen} | {exp} | {act} | {reason} |")
        lines.append("")

    lines.append("## Full results")
    lines.append("")
    lines.append("| TC | Scenario | Expected (sheet) | Actual (this run) | Result detail | Reason / key signal | Time |")
    lines.append("|---|---|---|---|---|---|---|")
    for tid, scen, exp, act, st, reason in executed:
        detail = " · ".join(st.get("docs", []) + st.get("cross_checks", []))
        conf = f" — face {st['face_confidence']}%" if st.get("face_confidence") else ""
        lines.append(f"| {tid} | {scen} | {exp or '—'} | {act} | {detail} | "
                     f"{reason}{conf} | {st.get('elapsed', '—')}s |")
    # no-data section
    lines.append("")
    lines.append("## Not executed (no test data)")
    lines.append("")
    lines.append("| TC | Scenario | Note |")
    lines.append("|---|---|---|")
    for n in range(1, 168):
        tid = f"TC-{n:03d}"
        st = states.get(tid)
        if mode_for(n) is None:
            lines.append(f"| {tid} | {cases[tid]['scenario']} | Standalone selfie case — no campaign data; scenario covered by TC-087–TC-116 combos |")
        elif st is None:
            lines.append(f"| {tid} | {cases[tid]['scenario']} | Test data folder `{user_dir(n)}` missing |")
    lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")

    import csv as _csv
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f)
        # the source sheet's own header row is preserved in csv_out
        w.writerows(csv_out)

    print(f"[suite] report: {out_md}")
    print(f"[suite] filled sheet: {out_csv}")
    print(f"[suite] pass={counts['Pass']} fail={counts['Fail']} errors={counts.get('ERROR',0)} "
          f"no_data={counts['NO_DATA']} | vs sheet: match={match_counts['match']} "
          f"mismatch={match_counts['mismatch']} no_expected={match_counts['no_expected']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tc", action="append", help="Restrict to specific TC ids (repeatable)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--no-retry", action="store_true", help="Do not retry ERROR verdicts")
    ap.add_argument("--force", action="store_true", help="Re-run even if state JSON already exists")
    ap.add_argument("--reference-date", type=str, default=None, help="Override campaign reference date (YYYY-MM-DD)")
    args = ap.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    STATE_DIR.mkdir(exist_ok=True)

    if not args.report_only:
        execute(
            args.workers,
            only=set(args.tc) if args.tc else None,
            retry_errors=not args.no_retry,
            force=args.force,
            ref_date_override=args.reference_date,
        )

    stamp = date.today().isoformat()
    out_md = SCRIPTS / "test_reports" / f"ni6_suite_report_{stamp}.md"
    out_csv = SCRIPTS / "test_reports" / f"Ni6_test_report_filled_{stamp}.csv"
    out_md.parent.mkdir(exist_ok=True)
    build_report(out_md, out_csv)


if __name__ == "__main__":
    main()
