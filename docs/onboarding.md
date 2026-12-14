# ni6 — Onboarding Guide

> A map of the NI6 codebase for new contributors. Written 2026-10-08 against branch `dev` (HEAD `6036a84`). When this doc drifts from the code, trust the code — and please update the doc.

## 1. What it is

**NI6 (Neutral Intelligence Service 6)** — a self-custody **KYC / document-verification backend** by immin.io (GPL-3.0). A FastAPI service that ingests signed, encrypted document submissions (passports, bank statements, ID cards, tax statements, resumes, video selfies) and runs them through an ML verification pipeline: OCR field extraction, country-specific rules, forgery detection, face matching, liveness/gesture checks, and OSINT/PEP screening. Deployed as **multiple peer instances** (ports 12410–12412 locally) with signed-HTTP replication between them.

## 2. Tech stack

| Layer | Choice |
|---|---|
| Runtime | Python 3.10–3.12 (3.11 recommended), **Poetry** |
| API | FastAPI + uvicorn (port **12410**), slowapi rate limiting |
| DB | **MySQL 8** (`osint_db1`), RethinkDB (legacy OTP sync), S3/boto3 |
| ML | torch + tensorflow (PhotoHolmes forgery — vendored at `app/photoholmes/`), DeepFace fork (`app/deepface/`), DocTR OCR, MediaPipe (gesture selfie OTP), GLiNER/spaCy/nltk (NER + adverse media) |
| LLM | Ollama-hosted **Qwen2.5-VL** vision model for field extraction (`LLM_API_URL`, `LLM_VISION_MODEL`) |
| Crypto | ECDSA signed requests, hybrid/ECIES-encrypted PII, LightPHE, 2-of-3 **secret sharing** for key recovery |
| Peers | No message broker — signed HTTP events (`app/core/key/internal_signature.py`) |

## 3. Directory map

- `app/main.py` — entry point; torch patch, router wiring, startup env validation, uvicorn
- `app/api/` — FastAPI routers: jobs, keys, OTP, deletion, secret share, **internal peer-sync**
- `app/services/` — ~55 modules: the heart (pipeline, job manager/worker, peer replication, LLM, OSINT)
- `app/core/` — `job_queue.py`, crypto (`key/`), bank-statement key-field analysis, model wrappers, `db/database.py`
- `app/repositories/` — MySQL data access (`job_repository.py`, `document_submission_repository.py` are the big ones)
- `app/dto/`, `app/config/`, `app/helper/`, `app/utils/` — Pydantic models, env config, OCR/face helpers, MRZ/preprocessing utils
- `schema/` — `schema.sql` + 18 migrations (applied via `scripts/apply_migration.py`)
- `scripts/` — test harness, report generator, stress runner
- `docs/` — `API.md` (full API reference), `TESTING_GUIDE.md`, `OSINT_SCREENING.md`, `workflows/` (deep per-workflow technical docs — start at `docs/workflows/README.md`), GitHub-Pages site
- `deploy/` — multi-instance start/stop/status scripts, DB setup
- Root — `README.md` (product + architecture + quick start), `MULTI_DEVICE_STATE_IMPLEMENTATION.md` (per-device verification state design)

## 4. The core flow (worth reading in this order)

1. **Intake** — `POST /analyze-async-signed` (`app/api/job_endpoints.py:95`): ECDSA signature check against `user_keys`/`otp` tables, decrypt the encrypted envelope, then `JobManager.create_job`.
2. **Job creation** (`app/services/job_manager.py:216`) — the *role-aware* logic (recent work):
   - **Shadow-instance drop rule** (commit a5c52fb): if `LLM_API_URL` is unset and the job needs the vision LLM (`_request_requires_vision_llm`) → accepted but **silently dropped** (fake success, no row, no client error).
   - Selfie & key-recovery jobs run **locally on every instance** (local models only / all shares needed) and are **excluded from peer replication** (commits fe05bac, f23bab3).
   - Everything else: persist row → enqueue in-memory `JobQueue` (`app/core/job_queue.py`) → fire-and-forget broadcast to peers.
3. **Worker** — background thread loop in `app/services/document_analysis_worker.py` (`_worker_loop` → `_process_job`) dispatches by `document_type` to `sequential_*_service` processors: `video_selfie_service` (gesture OTP), `sequential_selfie_service` (face/liveness), `sequential_passport_service` (Qwen-VL extraction + MRZ + face match), `sequential_bank_statement_service`, `sequential_id_card_service` (incl. Singapore NRIC / PAN / UAE TRC extractors in `app/services/extractors/`), `sequential_tax_statement_service`, `sequential_resume_service`, `key_recovery_service`, `generic_document_service` (auto mode). All sequential processors inherit `app/services/sequential_document_processor_base.py`: validate → OCR/extract → country rules → PhotoHolmes forgery → score.
4. **LLM extraction** — `app/services/llm_service.py` + `app/services/extractors/qwen_*.py`; **PDF text-layer fallback** (`sequential_bank_statement_service.py`, `_apply_pdf_text_layer_fallback`, commit 6036a84) recovers fields the vision model missed via pypdf, logged with `method: pdf_text_layer`.
5. **Result** — store ECIES-encrypted submission in `document_submissions` → increment per-device verification state (see `MULTI_DEVICE_STATE_IMPLEMENTATION.md`) → delete the job row → broadcast result to peers → optional client callback. Scores: docs-auth and ID-verification computed in `job_endpoints.py`.
6. **Peer replication** (commit 56fd42d) — `job_broadcast_service.py` sends `job_created` / `job_result` / `job_failed` events to `PEER_INSTANCES` → `app/api/internal_sync_endpoints.py` (`sync_job_event`) → `replication_handlers.py` stores **shadow rows** (with `processing_server` set). `shadow_job_recovery_service.py` resolves pending shadows on startup by asking the processing server; stale ones are failed after `SHADOW_JOB_TTL_HOURS`. `startup_sync_service.py` pulls jobs/OTPs from peers on boot.

> **Key mental model**: an instance's role (origin vs shadow) is decided *solely* by whether `LLM_API_URL` is set (`app/config/llm_config.py`, `is_llm_server_configured`).

## 5. Data layer

- **MySQL** (primary): `user_keys` (per-device key + `verification_state`), `user_keys_pending`, `otp`, `document_analysis_jobs` (queue table, incl. `processing_server` column from migration 010), `document_submissions` (ECIES-encrypted PII + scores + job_id), `face_biometrics`, `user_identity_index`, `banks` (SWIFT lookup data — migrations 004–011), sanctions/PEP tables.
- Schema lives in `schema/schema.sql`; migrations in `schema/migrations/` (docker-compose mounts `./schema` as initdb).
- Repositories in `app/repositories/` — notably `job_repository.py` (incl. `create_replicated_job`, `fail_stale_replicated_jobs`) and `document_submission_repository.py` (incl. `create_submission_from_peer`, rate limiting, max-state queries).

## 6. API surface

Routers wired in `app/api/__init__.py`; path constants in `app/api/endpoint.py`; full reference in `docs/API.md`.

- **Health** — `GET /health` etc. (queue + model status)
- **Jobs** — `POST /analyze-async-signed`, `POST /verification`
- **Keys** — public key fetch/create, key recovery; admin key management endpoints
- **OTP** — random-number request/verify/status
- **User deletion**, **secret share** (initiate / submit shares / recover)
- **Internal peer API** (signed with `InternalSignature` headers, auth via `PEER_PUBLIC_KEYS`) — jobs/OTP sync, job events, job status, health, public key

## 7. Testing

- **Unit tests**: `app/tests/` (`test_job_replication.py`, `test_mrz_parser.py`, `test_image_preprocessing.py`) — `poetry run python -m pytest app/tests/`
- **Pipeline harness** (primary tool): `scripts/test_verification.py --mode full|passport|bank|pan_card|auto` against `scripts/test_data/user_001..014`. Prereqs:
  - Ollama vision LLM reachable via SSH tunnel on `localhost:11434`
  - MySQL `banks` table populated (migration 009 data → ~74 banks), or every bank statement fails SWIFT lookup
- **Reports**: `poetry run python scripts/generate_test_report.py <log> [log2] --out scripts/test_reports/<name>.md`
- **Stress runner**: `scripts/stress_test.py` runs the harness as N concurrent subprocesses with pre-flight checks (LLM endpoint, test data, banks table), a load/downtime monitor, and p50/p90/p95 latency summaries → `scripts/stress_runs/`. It drives the service layer in-process — it does **not** test API-level behavior (signing, job queue, peer replication). See `docs/TESTING_GUIDE.md` §2.5.

## 8. Known context & gotchas

- **Test-data staleness**: bank-statement PDFs are dated Jan–Mar 2026, so they fail the 90-day freshness rule when run after ~Jun 2026 — data-driven, not extraction bugs.
- **Known robustness gaps** (2026-09-01 14-user / 42-document run, report in `scripts/test_reports/report_2026-09-01_full.md`): vision model misreads MRZ expiry on tall-aspect passport scans; TIFF passports rejected by the preprocessing allow-list (JPEG/PNG/GIF/WebP/BMP only); the generic/auto document path does not enforce expiry; borderline face-match cases near the 70% threshold. These are **policy/ML-threshold decisions, not code bugs** — don't "fix" them without a product decision.
- **Role of `.env`**: `.env.example` (13KB) is the config contract; instance role, peers, LLM endpoint, TTLs are all env-driven.

## 9. Recent history (as of this writing)

The last five commits built the **shadow-instance architecture**:

1. `56fd42d` — peer job replication with shadow rows and result sharing (the big one: broadcast service, replication handlers, shadow recovery, migration 010)
2. `a5c52fb` — silently drop LLM-dependent submissions on shadow instances
3. `fe05bac` — process selfie and key-recovery jobs locally on shadow instances
4. `f23bab3` — keep selfie and key-recovery jobs entirely out of peer replication
5. `6036a84` — PDF text-layer fallback + test-report generation (current HEAD)
