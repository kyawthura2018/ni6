# Document Verification Test Guide

How to run the document-verification pipeline against the sample user data in
`scripts/test_data/`, and how to produce per-user result reports.

- **Test harness:** `scripts/test_verification.py`
- **Report generator:** `scripts/generate_test_report.py`
- **Test data:** `scripts/test_data/user_001/` … `user_014/` (41 files)
- **Reports:** `scripts/test_reports/`

---

## 1. Prerequisites

### 1.1 Python environment

All commands run through Poetry (Python 3.11):

```bash
poetry install          # first time only
poetry run python scripts/test_verification.py --help
```

### 1.2 Vision LLM (Ollama tunnel)

Field extraction uses the `qwen3.5:4b` vision model served by Ollama on a
remote host. Forward it to localhost before running tests:

```bash
ssh -N -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
  -L 11434:127.0.0.1:11434 -i ~/.ssh/<your-key>.pem <user>@<ollama-server-host>
```

`<user>@<ollama-server-host>` is the host running the Ollama service with the
`qwen3.5:4b` model (add it to your `.env` or shell profile rather than
committing it).

Verify:

```bash
curl -s --max-time 3 http://localhost:11434/api/tags
# expected: JSON containing "qwen3.5:4b"
```

> The tunnel binds the local port **at startup** — if it was started while
> another process held port 11434 it will sit idle with a dead forward.
> `lsof -nP -iTCP:11434 -sTCP:LISTEN` shows who actually owns the port.
> Re-run tests only after the curl above returns the model list.

### 1.3 MySQL and the `banks` table

Bank statements fail their SWIFT lookup if `osint_db1.banks` is empty or
missing. It should contain ~74 rows (seed + migration 009 data):

```bash
# Populate if needed (INSERT IGNORE — safe to re-run):
sed -n '64,163p' schema/migrations/009_consolidated_migrations.sql \
  | sed 's/INSERT INTO banks/INSERT IGNORE INTO banks/' > /tmp/banks_extra.sql
mysql -h127.0.0.1 -P3306 -uroot -p osint_db1 < /tmp/banks_extra.sql
```

Smoke-check the lookup:

```bash
poetry run python -c \
  "from app.core.key_injection.bank_database_lookup import get_bank_database_lookup as g; print(g().lookup_by_name('DBS','SG'))"
# expected: DBSSSGSG / DBS Bank Ltd
```

---

## 2. Running tests

From the repo root:

```bash
poetry run python scripts/test_verification.py --mode full 2>&1 | tee /tmp/full_run.log
```

Always tee the output to a file — the report generator parses these logs.

### 2.1 Modes

| Mode | Behaviour |
|------|-----------|
| `full` | Whole per-user flow: selfie → passport (face match if selfie present) → bank statements (name cross-check vs passport) → ID cards / PAN / misc. **One passport per user** (the first found). |
| `passport` | Every passport file of every user. Face matching auto-skipped. Use for the format/size/color variants in `user_014/`. |
| `bank` | Bank statements only; passport name cross-checks skipped. |
| `pan_card` | PAN cards only. |
| `auto` | Generic document service, filename-hinted routing. |

### 2.2 Flags

| Flag | Effect |
|------|--------|
| `--user user_006` | Restrict to one user (repeatable: `--user user_001 --user user_002`) |
| `--folder <path>` | Alternate test-data directory (default `scripts/test_data`) |
| `--skip-photoholmes` | Skip forgery detection — roughly 3× faster |
| `--skip-face` | Skip face matching |
| `--detailed` / `-d` | Compact output |
| `--extractor spatial` | Bank statements: geometry-based extractor instead of default |

### 2.3 Useful invocations

```bash
# 45-second smoke test of the fullest user (selfie + passport + NRIC + bank)
poetry run python scripts/test_verification.py --mode full --user user_006

# Full 14-user regression (~8 min)
poetry run python scripts/test_verification.py --mode full 2>&1 | tee /tmp/full_run.log

# All passport format/size/color variants (~4 min)
poetry run python scripts/test_verification.py --mode passport --user user_014 2>&1 | tee /tmp/user014.log

# Bank statements only, fast (no forgery detection)
poetry run python scripts/test_verification.py --mode bank --skip-photoholmes
```

### 2.4 How files are discovered

`scripts/test_verification.py` scans each `user_XXX/` folder and classifies
files **by filename** (see `DocumentTypeDetector.DOC_TYPE_PATTERNS`):
`selfie`, `passport`, `nric`/`id`, `bank`/`statement`, `pan`, `tax`, `trc`.
Extensions: `.jpg/.jpeg/.png/.pdf/.bmp/.tiff/.webp`.

Files with no type hint in the name (e.g. `362932.jpeg`, `misc.png`) fall into
`other` and run through the generic document path in `full` mode.

### 2.5 Stress testing (concurrent runs)

`scripts/stress_test.py` runs the harness as N concurrent processes (one user
per process) and aggregates per-stage latency across all logs:

```bash
# Sequential baseline first, then a concurrent run to compare against it
poetry run python scripts/stress_test.py --mode full -c 1
poetry run python scripts/stress_test.py --mode full -c 4

# Compare the stress run against the baseline
poetry run python scripts/stress_test.py --mode full -c 4 --compare scripts/stress_runs/<baseline_dir>

# More samples than the 14 users allow: repeat the user set
poetry run python scripts/stress_test.py --mode passport -c 8 --rounds 2

# Show what would run without launching anything
poetry run python scripts/stress_test.py --mode full -c 4 --dry-run
```

Output lands in `scripts/stress_runs/<timestamp>_cN_<mode>/`: one log per
user-round, `summary.md` (per-stage p50/p90/p95, per-user wall time, failure
reasons, LLM-endpoint downtime during the run) and `summary.json` (for
`--compare`). The runner pre-flights the §1.2 tunnel, the §1.3 banks table,
and warns when `LLM_API_URL` is empty (shadow-only mode).

Keep in mind: each concurrent process loads its own copy of the ML models, so
memory/GPU use scales with `-c`; and all processes share the single Ollama
endpoint, which is usually the bottleneck. Re-aggregate an existing run
directory with `--parse-only <dir>` (e.g. after tweaking parsing).

---

## 3. Generating reports

```bash
poetry run python scripts/generate_test_report.py <log> [more.log ...] --out scripts/test_reports/<name>.md
```

- Accepts one or more logs and merges them (e.g. a full run + a passport run).
- Emits a per-user/per-document table (result, time, confidence, failure
  reason), cross-checks (face match, name match), a failure-pattern matrix by
  document type, and a coverage table (files on disk vs files tested).
- Also prints a short per-type pass/fail summary to stdout.

Example — combined report from a full regression plus the variant run:

```bash
poetry run python scripts/generate_test_report.py /tmp/full_run.log /tmp/user014.log \
  --out scripts/test_reports/report_$(date +%F)_full.md
```

---

## 4. Interpreting results

### 4.1 Result lines

Passport/bank/ID sections print `Result: ✓ PASSED` / `✗ FAILED` with
`Processing Time`, optional `Confidence`, and a `Validation Error` describing
the first failing check. Misc documents print `File: … / Result: PASS`.

### 4.2 Known failure reasons and what they mean

| Validation error | Meaning |
|---|---|
| `Statement too old: N days (max: 90)` | Freshness policy. The sample statements are dated Jan–Mar 2026, so they age out of the 90-day window over time — **a data problem, not an extraction bug**. Regenerate/refresh statement dates before treating this as a regression. |
| `missing fields: account_number (missing)` | Vision model found no account number. Correct behaviour for redacted samples (the DBS statement is blacked out). Credit-card TRNs are deliberately *not* reused as account numbers. |
| `Bank 'X' not found in SWIFT codes` | Bank missing from the `banks` table (e.g. IDBI). Add the row rather than loosening validation. |
| `Face match confidence 67.7% below threshold 70.0%` | Deterministic borderline ML result (DeepFace Facenet512 vs selfie). A threshold-policy decision, not a bug. |
| `Failed at step expiry_check` | Either a genuinely expired document, or the vision model misread the MRZ expiry (seen on extreme aspect-ratio variants). Compare `date_of_expiry` across variants. |
| `Failed at step preprocessing: Invalid image format` | TIFF is rejected by the preprocessing allow-list (JPEG/PNG/GIF/WebP/BMP only). |

### 4.3 Baseline (2026-09-01 full run)

42 documents / 14 users / 100% file coverage —
selfie 1/1, id_card 3/3, pan_card 1/1, misc 3/3, passport 19/22, bank 0/12
(bank failures were 10× stale dates, 2× missing account number, 1× IDBI not in
DB). Full report: `scripts/test_reports/report_2026-09-01_full.md`.

### 4.4 Robustness notes for passports (user_014 variants)

- Sizes 2×/3×/4× upscale, grayscale/palette/CMYK/RGBA color modes, and
  JPEG/PNG/BMP/WebP/PNG-alpha formats all pass.
- Extreme **tall** aspect ratio caused an MRZ expiry misread (2035→2025) and a
  wrongful expiry rejection; a silent digit transposition (2035-10-08 →
  2035-08-10) also occurred but passed validity. Watch expiry values, not just
  pass/fail.
- `fake_passport.png` passes the full pipeline including PhotoHolmes on a
  machine where only 4/9 forgery methods have weights loaded — do not treat
  this environment's forgery detection as production-representative.

### 4.5 Service-path inconsistency to be aware of

The strict passport path enforces expiry; the generic/auto document path does
**not** (an expired UAE passport passed via a `misc` file). If expiry must be
enforced everywhere, that is a product decision to make in
`GenericDocumentService`.

---

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Qwen3-VL extraction failed: All connection attempts failed` | Tunnel down or bound by a dead process. Re-check §1.2. |
| Every bank statement fails `Bank … not found in SWIFT codes` | `banks` table empty — re-run §1.3. |
| `Table 'osint_db1.banks' doesn't exist` in logs | Apply the schema from `schema/schema.sql` (banks DDL) first, then §1.3. |
| `WorldCheckSettings` validation error at import | `WORLDCHECK_API_KEY/API_SECRET/GROUP_ID` are optional; empty defaults are fine — screening is skipped when unset. |
| Report shows fewer docs than files on disk | A log was parsed whose mode skipped those files (e.g. `full` tests only the first passport per user). Add the `passport`-mode log, or re-run the missing mode. |
| Runs hang mid-document | The tunnel dropped mid-run. Kill and restart it; re-run. |
