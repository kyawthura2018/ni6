# NI6 Workflow Documentation — Developer Reference

> Detailed technical documentation of every workflow in the NI6
> (IM-OSINT) backend, written for developers. Based on branch `dev` @
> `6036a84` (2026-10-29). **When a doc drifts from the code, trust the code —
> and please update the doc.**
>
> Companion docs: [`docs/API.md`](../API.md) (endpoint reference),
> [`docs/onboarding.md`](../onboarding.md) (orientation),
> [`docs/TESTING_GUIDE.md`](../TESTING_GUIDE.md) (test harness),
> `MULTI_DEVICE_STATE_IMPLEMENTATION.md` (state-machine design).

---

## The big picture

NI6 is a FastAPI KYC/verification backend deployed as **multiple peer
instances**. A client onboards by requesting an OTP (carrying a Shamir share
of its private key to each instance), submitting a liveness selfie that
consumes the OTP, then submitting documents (passport, bank statement, …).
Verification progress is tracked per device (`user_keys`) and per identity
(`user_identity_index`); recovery works by proving your face (image or
gesture video) against stored biometrics and collecting re-encrypted shares
from the instances.

```
                              ┌───────────────────────────────────────────┐
                              │              Client device                │
                              │  secp256k1 keypair · Shamir 2-of-3 split  │
                              └───────┬─────────────────┬─────────────────┘
                                      │ signed+encrypted HTTP (per instance)
              ┌───────────────────────▼─────────────────▼──────────────────────┐
              │                    NI6 instance 1..3 (peers)                    │
              │                                                                       │
              │  API layer (ECDSA-signed endpoints, hybrid envelopes)             │
              │      │                                                                │
              │  JobManager ── in-memory JobQueue ──► DocumentAnalysisWorker       │
              │      │  (MySQL row + peer broadcast for LLM jobs)                 │
              │      ▼                                                                │
              │  Sequential processors:  selfie / video / passport / bank / tax /  │
              │  resume / IDs / generic  →  DocTR OCR · PhotoHolmes forgery ·      │
              │  Qwen-VL extraction · Facenet512 + FasNet · OSINT screening        │
              │      │                                                                │
              │  Repositories → MariaDB (osint_dbN) + OSSPEP DB (sanctions/PEP)    │
              │                                                                       │
              │  Roles: LLM_API_URL set ⇒ origin (processes + replicates);         │
              │         empty ⇒ shadow (drops LLM jobs, runs local-model jobs)     │
              └───────────────────────────────────────────────────────────────────┘
```

Onboarding state machine (per device and per identity): `0` initial →
`1` selfie → `2` passport → `3` bank statement (complete). Expiry of the
bank statement (6 mo) or passport (< 6 mo validity) downgrades the state
daily.

---

## Workflow index

| # | Document | What it covers |
|---|---|---|
| 01 | [System Startup & Model Lifecycle](01-system-startup.md) | Boot sequence, torch patches, device/framework coordination, ML preloading, worker startup |
| 02 | [Authentication: Signed Requests & Envelopes](02-authentication-signed-requests.md) | ECDSA signature pattern, replay windows, the three encryption envelopes, peer auth, rate limits |
| 03 | [OTP Workflow](03-otp-workflow.md) | Signed OTP request, SMS delivery, cross-instance sync, and OTP consumption inside selfie flows |
| 04 | [Job Lifecycle](04-job-lifecycle.md) | Submission → validation → queue → worker → statuses/retries → callbacks → ETA |
| 05 | [Document Verification Pipeline](05-document-verification-pipeline.md) | Per-document-type processing: dispatch table, base-class phases, passport/bank/tax/resume/ID pipelines, scoring |
| 06 | [Selfie Verification (Image)](06-selfie-verification.md) | OTP-in-image, PhotoHolmes, face extraction + anti-spoofing, embedding storage, multi-device triage |
| 07 | [Video Selfie & Gesture OTP](07-video-selfie-gesture-otp.md) | Gesture-OTP encoding, frame schedule, MediaPipe hands, liveness |
| 08 | [Key Management & Multi-Device State](08-key-management-multi-device.md) | Device keys, pending→registered migration, verification state machine, add/remove key |
| 09 | [Secret Share Recovery](09-secret-share-recovery.md) | Temp keypair, biometric identity resolution, share re-encryption, delivery |
| 10 | [OSINT Screening](10-osint-screening.md) | Sanctions/PEP (OSSPEP), face-verified negative news, risk scoring, World-Check |
| 11 | [LLM Field Extraction](11-llm-field-extraction.md) | Qwen vision extractors, JSON-parsing defenses, PDF text-layer fallback, NLP stack |
| 12 | [Peer Replication & Shadow Instances](12-peer-replication-shadow-instances.md) | Origin/shadow roles, shadow rows, result sharing, crash recovery |
| 13 | [Data Lifecycle](13-data-lifecycle.md) | Cleanup workers, expiry downgrades, user deletion, encryption-at-rest map |

## Suggested reading paths

- **New to the codebase**: 01 → 02 → 04 → 05 (then `docs/onboarding.md`).
- **Client integrator**: 02 → 03 → 06/07 → 04 (submission + status) → `docs/API.md`.
- **Ops / deployment**: 01 → 12 → 13 (roles, peers, SEED, retention).
- **Working on verification logic**: 05 → 06 → 07 → 10 → 11.

## Conventions used in these docs

- Every doc ends with a **"Known quirks"** section: behaviors that look like
  bugs, dead code, or doc/code mismatches, observed at the commit above.
  They are documented, not judged — check whether a quirk is intentional
  (some are deliberate policy) before "fixing" it.
- File references are `path/to/file.py` + function/class names; line numbers
  are avoided (they rot fastest).
- The material facts (routes, statuses, thresholds, env vars) were verified
  against the working tree, including spot-checks of the highest-impact
  claims.

## Cross-cutting quick reference

**Job statuses**: `pending → processing → (deleted | failed | completed(fallback))`; retries ≤ `MAX_JOB_RETRIES` (3); per-job timeout 300 s.

**Key env vars**: `SEED` (instance crypto root — never rotate casually),
`LLM_API_URL` (origin vs shadow role), `INSTANCE_URL` / `PEER_INSTANCES` /
`PEER_PUBLIC_KEYS` (topology), `VERIFICATION_*` (thresholds),
`AWS_OTP_EXPIRY_MINUTES`, `SHADOW_JOB_TTL_HOURS`, `JOB_TIMEOUT_SECONDS`.

**Data stores**: per-instance MariaDB `osint_dbN` (10 tables — see
`schema/schema.sql`), shared OSSPEP MariaDB (sanctions/PEP, read-only),
in-memory queue + rate-limit store. RethinkDB references in configs are
vestigial — sync is signed HTTP.
