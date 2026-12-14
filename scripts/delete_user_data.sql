-- ============================================================
-- Delete one user's data from all user tables (IM-OSINT / ni6)
-- ============================================================
-- Mirrors the deletion order of app/services/user_deletion_service.py
-- (document_analysis_jobs -> document_submissions -> face_biometrics
--  -> otp -> user_keys -> user_identity_index) and additionally covers
-- rows the API service misses:
--   * user_keys_pending (staging table, no user_identity_id column)
--   * user_keys rows with NULL user_identity_id (pre-verification state)
--   * peer-replicated document_analysis_jobs shadow rows that carry
--     user_identity_id but no client_public_key
--
-- Usage:
--   1. Fill in ONE identifier in the "IDENTIFY THE USER" block below
--      (leave the others NULL). All identifiers must be NULL except
--      the one(s) you set.
--   2. Optional age cutoff: set @created_before to only delete rows
--      created BEFORE that timestamp. The user's latest registration
--      (and anything newer) is kept. NULL = no age filtering.
--   3. Dry run: run everything up to the "PREVIEW" block and stop
--      (comment out the DELETE section) to see what would be removed.
--   4. Full run:
--      mysql -h <host> -u <user> -p osint_db1 < scripts/delete_user_data.sql
--
-- Everything runs in one transaction and commits at the very end.
-- Temp tables are used because MySQL/MariaDB forbids selecting from a
-- table inside a DELETE on that same table.
--
-- NOTE: deletes face_biometrics too, which also lifts the
-- trg_face_biometrics_cross_identity_check duplicate-face block if you
-- re-register the same face under a new identity.
--
-- NOTE: Temp tables are never referenced more than once per SQL statement
-- so this script works on both MySQL 8.0 and MariaDB 11.7+/13.x.

-- Align session variable collation with the target database collation to avoid
-- "Illegal mix of collations" errors across client defaults.
SET SESSION collation_connection = @@collation_database;

-- ===============================================
-- IDENTIFY THE USER -- fill in ONE of these
-- ===============================================
SET @user_identity_id = NULL;   -- user_identity_index.id (UUID)
SET @mobile_number    = NULL;   -- exact stored value in user_keys/otp (with or without prefix depending on endpoint; check lookup helper if unsure)
SET @public_key       = NULL;   -- hex client/device public key from user_keys.user_public_key
SET @email            = NULL;   -- email used for OTP delivery

-- Age cutoff: delete only rows created BEFORE this timestamp.
-- NULL = delete all matched rows regardless of age.
-- Set this to keep the user's latest registration untouched, e.g.:
-- SET @created_before = '2026-06-01 00:00:00';
SET @created_before = NULL;

-- Normalize blank/whitespace inputs to NULL so empty strings never match.
SET @user_identity_id = NULLIF(TRIM(@user_identity_id), '');
SET @mobile_number    = NULLIF(TRIM(@mobile_number), '');
SET @public_key       = NULLIF(TRIM(@public_key), '');
SET @email            = NULLIF(TRIM(@email), '');
SET @created_before   = NULLIF(TRIM(@created_before), '');

-- Lookup helper if you only know the registered name or are unsure of the
-- mobile format (uncomment to run on its own):
-- SELECT k.user_identity_id, k.mobile_number, k.user_public_key, i.full_name,
--        i.verification_state, i.created_at
-- FROM user_keys k LEFT JOIN user_identity_index i ON i.id = k.user_identity_id
-- WHERE i.full_name LIKE '%YOUR NAME%';

START TRANSACTION;

-- ===============================================
-- Resolve identity ids and device public keys into temp tables
-- (3-pass transitive resolution; each statement opens each temp table <= 1x)
-- ===============================================
DROP TEMPORARY TABLE IF EXISTS tmp_del_uids;
CREATE TEMPORARY TABLE tmp_del_uids (user_identity_id VARCHAR(255) PRIMARY KEY) ENGINE=InnoDB;

DROP TEMPORARY TABLE IF EXISTS tmp_del_pkeys;
CREATE TEMPORARY TABLE tmp_del_pkeys (public_key VARCHAR(512) PRIMARY KEY) ENGINE=InnoDB;

-- Pass 1: Seed device public keys directly matching @public_key, @mobile_number, or @email
INSERT IGNORE INTO tmp_del_pkeys (public_key)
SELECT @public_key FROM DUAL
WHERE @public_key IS NOT NULL;

INSERT IGNORE INTO tmp_del_pkeys (public_key)
SELECT LEFT(user_public_key, 512) FROM user_keys
WHERE user_public_key IS NOT NULL AND user_public_key != ''
  AND ((@public_key    IS NOT NULL AND user_public_key = @public_key)
    OR (@mobile_number IS NOT NULL AND mobile_number   = @mobile_number));

INSERT IGNORE INTO tmp_del_pkeys (public_key)
SELECT LEFT(user_public_key, 512) FROM user_keys_pending
WHERE user_public_key IS NOT NULL AND user_public_key != ''
  AND ((@public_key    IS NOT NULL AND user_public_key = @public_key)
    OR (@mobile_number IS NOT NULL AND mobile_number   = @mobile_number));

INSERT IGNORE INTO tmp_del_pkeys (public_key)
SELECT public_key FROM otp
WHERE public_key IS NOT NULL AND public_key != ''
  AND ((@public_key    IS NOT NULL AND public_key    = @public_key)
    OR (@mobile_number IS NOT NULL AND mobile_number = @mobile_number)
    OR (@email         IS NOT NULL AND email         = @email));

-- Pass 2: Resolve all matching user_identity_ids from any identity-bearing table
INSERT IGNORE INTO tmp_del_uids (user_identity_id)
SELECT id FROM user_identity_index
WHERE @user_identity_id IS NOT NULL AND id = @user_identity_id;

INSERT IGNORE INTO tmp_del_uids (user_identity_id)
SELECT DISTINCT user_identity_id FROM face_biometrics
WHERE @user_identity_id IS NOT NULL AND user_identity_id = @user_identity_id;

INSERT IGNORE INTO tmp_del_uids (user_identity_id)
SELECT DISTINCT user_identity_id FROM user_keys
WHERE user_identity_id IS NOT NULL AND user_identity_id != ''
  AND ((@user_identity_id IS NOT NULL AND user_identity_id = @user_identity_id)
    OR (@mobile_number    IS NOT NULL AND mobile_number    = @mobile_number)
    OR user_public_key IN (SELECT public_key FROM tmp_del_pkeys));

INSERT IGNORE INTO tmp_del_uids (user_identity_id)
SELECT DISTINCT user_identity_id FROM document_submissions
WHERE user_identity_id IS NOT NULL AND user_identity_id != ''
  AND ((@user_identity_id IS NOT NULL AND user_identity_id = @user_identity_id)
    OR client_public_key IN (SELECT public_key FROM tmp_del_pkeys));

INSERT IGNORE INTO tmp_del_uids (user_identity_id)
SELECT DISTINCT user_identity_id FROM document_analysis_jobs
WHERE user_identity_id IS NOT NULL AND user_identity_id != ''
  AND ((@user_identity_id IS NOT NULL AND user_identity_id = @user_identity_id)
    OR client_public_key IN (SELECT public_key FROM tmp_del_pkeys));

-- Pass 3: Expand device public keys to all devices linked to resolved identities
-- (intentionally does NOT expand across mobile_number to avoid touching newer separate registrations)
INSERT IGNORE INTO tmp_del_pkeys (public_key)
SELECT LEFT(user_public_key, 512) FROM user_keys
WHERE user_public_key IS NOT NULL AND user_public_key != ''
  AND user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids);

INSERT IGNORE INTO tmp_del_pkeys (public_key)
SELECT client_public_key FROM document_submissions
WHERE client_public_key IS NOT NULL AND client_public_key != ''
  AND user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids);

INSERT IGNORE INTO tmp_del_pkeys (public_key)
SELECT client_public_key FROM document_analysis_jobs
WHERE client_public_key IS NOT NULL AND client_public_key != ''
  AND user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids);

-- ===============================================
-- PREVIEW -- rows about to be deleted (all should be 0 if the
-- identifiers above did not match anything; check before continuing)
-- ===============================================
DROP TEMPORARY TABLE IF EXISTS tmp_del_preview;
CREATE TEMPORARY TABLE tmp_del_preview (
    seq INT PRIMARY KEY,
    table_name VARCHAR(64) NOT NULL,
    rows_to_delete BIGINT NOT NULL
) ENGINE=InnoDB;

INSERT INTO tmp_del_preview (seq, table_name, rows_to_delete)
SELECT 1, 'user_identity_index', COUNT(*)
FROM user_identity_index
WHERE id IN (SELECT user_identity_id FROM tmp_del_uids)
  AND (@created_before IS NULL OR created_at < @created_before)
  AND (@created_before IS NULL OR (
        NOT EXISTS (SELECT 1 FROM user_keys k WHERE k.user_identity_id = user_identity_index.id AND (k.created_at IS NULL OR k.created_at >= @created_before))
    AND NOT EXISTS (SELECT 1 FROM face_biometrics fb WHERE fb.user_identity_id = user_identity_index.id AND (fb.created_at IS NULL OR fb.created_at >= @created_before))
    AND NOT EXISTS (SELECT 1 FROM document_submissions ds WHERE ds.user_identity_id = user_identity_index.id AND (ds.submitted_at IS NULL OR ds.submitted_at >= @created_before))
    AND NOT EXISTS (SELECT 1 FROM document_analysis_jobs j WHERE j.user_identity_id = user_identity_index.id AND (j.created_at IS NULL OR j.created_at >= @created_before))
  ));

INSERT INTO tmp_del_preview (seq, table_name, rows_to_delete)
SELECT 2, 'user_keys', COUNT(*)
FROM user_keys
WHERE (user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids)
   OR user_public_key IN (SELECT public_key FROM tmp_del_pkeys)
   OR (@mobile_number IS NOT NULL AND mobile_number = @mobile_number))
  AND (@created_before IS NULL OR created_at < @created_before);

INSERT INTO tmp_del_preview (seq, table_name, rows_to_delete)
SELECT 3, 'user_keys_pending', COUNT(*)
FROM user_keys_pending
WHERE (user_public_key IN (SELECT public_key FROM tmp_del_pkeys)
   OR (@mobile_number IS NOT NULL AND mobile_number = @mobile_number))
  AND (@created_before IS NULL OR created_at < @created_before);

INSERT INTO tmp_del_preview (seq, table_name, rows_to_delete)
SELECT 4, 'document_analysis_jobs', COUNT(*)
FROM document_analysis_jobs
WHERE (user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids)
   OR client_public_key IN (SELECT public_key FROM tmp_del_pkeys))
  AND (@created_before IS NULL OR created_at < @created_before);

INSERT INTO tmp_del_preview (seq, table_name, rows_to_delete)
SELECT 5, 'document_submissions', COUNT(*)
FROM document_submissions
WHERE (user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids)
   OR client_public_key IN (SELECT public_key FROM tmp_del_pkeys))
  AND (@created_before IS NULL OR submitted_at < @created_before);

INSERT INTO tmp_del_preview (seq, table_name, rows_to_delete)
SELECT 6, 'face_biometrics', COUNT(*)
FROM face_biometrics
WHERE user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids)
  AND (@created_before IS NULL OR created_at < @created_before);

INSERT INTO tmp_del_preview (seq, table_name, rows_to_delete)
SELECT 7, 'otp', COUNT(*)
FROM otp
WHERE (public_key IN (SELECT public_key FROM tmp_del_pkeys)
   OR (@mobile_number IS NOT NULL AND mobile_number = @mobile_number)
   OR (@email IS NOT NULL AND email = @email))
  AND (@created_before IS NULL OR created_at < @created_before);

SELECT table_name, rows_to_delete FROM tmp_del_preview ORDER BY seq;
DROP TEMPORARY TABLE IF EXISTS tmp_del_preview;

-- ===============================================
-- DELETE -- same order as UserDeletionService
-- ===============================================
-- 1. Jobs (by client public key AND identity, catches peer shadow rows)
DELETE FROM document_analysis_jobs
WHERE (user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids)
   OR client_public_key IN (SELECT public_key FROM tmp_del_pkeys))
  AND (@created_before IS NULL OR created_at < @created_before);
SELECT ROW_COUNT() AS deleted_document_analysis_jobs;

-- 2. Submissions
DELETE FROM document_submissions
WHERE (user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids)
   OR client_public_key IN (SELECT public_key FROM tmp_del_pkeys))
  AND (@created_before IS NULL OR submitted_at < @created_before);
SELECT ROW_COUNT() AS deleted_document_submissions;

-- 3. Face biometrics
DELETE FROM face_biometrics
WHERE user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids)
  AND (@created_before IS NULL OR created_at < @created_before);
SELECT ROW_COUNT() AS deleted_face_biometrics;

-- 4. OTP records
DELETE FROM otp
WHERE (public_key IN (SELECT public_key FROM tmp_del_pkeys)
   OR (@mobile_number IS NOT NULL AND mobile_number = @mobile_number)
   OR (@email IS NOT NULL AND email = @email))
  AND (@created_before IS NULL OR created_at < @created_before);
SELECT ROW_COUNT() AS deleted_otp;

-- 5. Pending keys (not covered by the API deletion service)
DELETE FROM user_keys_pending
WHERE (user_public_key IN (SELECT public_key FROM tmp_del_pkeys)
   OR (@mobile_number IS NOT NULL AND mobile_number = @mobile_number))
  AND (@created_before IS NULL OR created_at < @created_before);
SELECT ROW_COUNT() AS deleted_user_keys_pending;

-- 6. Device keys (also catches NULL-identity rows for this mobile/key)
DELETE FROM user_keys
WHERE (user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids)
   OR user_public_key IN (SELECT public_key FROM tmp_del_pkeys)
   OR (@mobile_number IS NOT NULL AND mobile_number = @mobile_number))
  AND (@created_before IS NULL OR created_at < @created_before);
SELECT ROW_COUNT() AS deleted_user_keys;

-- 7. Identity index (last, like the service; skip if newer child rows are kept by @created_before)
DELETE FROM user_identity_index
WHERE id IN (SELECT user_identity_id FROM tmp_del_uids)
  AND (@created_before IS NULL OR created_at < @created_before)
  AND (@created_before IS NULL OR (
        NOT EXISTS (SELECT 1 FROM user_keys k WHERE k.user_identity_id = user_identity_index.id AND (k.created_at IS NULL OR k.created_at >= @created_before))
    AND NOT EXISTS (SELECT 1 FROM face_biometrics fb WHERE fb.user_identity_id = user_identity_index.id AND (fb.created_at IS NULL OR fb.created_at >= @created_before))
    AND NOT EXISTS (SELECT 1 FROM document_submissions ds WHERE ds.user_identity_id = user_identity_index.id AND (ds.submitted_at IS NULL OR ds.submitted_at >= @created_before))
    AND NOT EXISTS (SELECT 1 FROM document_analysis_jobs j WHERE j.user_identity_id = user_identity_index.id AND (j.created_at IS NULL OR j.created_at >= @created_before))
  ));
SELECT ROW_COUNT() AS deleted_user_identity_index;

-- ===============================================
-- RESIDUAL CHECK -- every count must be 0
-- (counts rows matching the deletion criteria that are OLDER than the cutoff)
-- ===============================================
DROP TEMPORARY TABLE IF EXISTS tmp_del_residual;
CREATE TEMPORARY TABLE tmp_del_residual (
    seq INT PRIMARY KEY,
    check_name VARCHAR(64) NOT NULL,
    remaining BIGINT NOT NULL
) ENGINE=InnoDB;

INSERT INTO tmp_del_residual (seq, check_name, remaining)
SELECT 1, 'document_analysis_jobs leftover', COUNT(*)
FROM document_analysis_jobs
WHERE (user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids)
   OR client_public_key IN (SELECT public_key FROM tmp_del_pkeys))
  AND (@created_before IS NULL OR created_at < @created_before);

INSERT INTO tmp_del_residual (seq, check_name, remaining)
SELECT 2, 'document_submissions leftover', COUNT(*)
FROM document_submissions
WHERE (user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids)
   OR client_public_key IN (SELECT public_key FROM tmp_del_pkeys))
  AND (@created_before IS NULL OR submitted_at < @created_before);

INSERT INTO tmp_del_residual (seq, check_name, remaining)
SELECT 3, 'face_biometrics leftover', COUNT(*)
FROM face_biometrics
WHERE user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids)
  AND (@created_before IS NULL OR created_at < @created_before);

INSERT INTO tmp_del_residual (seq, check_name, remaining)
SELECT 4, 'otp leftover', COUNT(*)
FROM otp
WHERE (public_key IN (SELECT public_key FROM tmp_del_pkeys)
   OR (@mobile_number IS NOT NULL AND mobile_number = @mobile_number)
   OR (@email IS NOT NULL AND email = @email))
  AND (@created_before IS NULL OR created_at < @created_before);

INSERT INTO tmp_del_residual (seq, check_name, remaining)
SELECT 5, 'user_keys_pending leftover', COUNT(*)
FROM user_keys_pending
WHERE (user_public_key IN (SELECT public_key FROM tmp_del_pkeys)
   OR (@mobile_number IS NOT NULL AND mobile_number = @mobile_number))
  AND (@created_before IS NULL OR created_at < @created_before);

INSERT INTO tmp_del_residual (seq, check_name, remaining)
SELECT 6, 'user_keys leftover', COUNT(*)
FROM user_keys
WHERE (user_identity_id IN (SELECT user_identity_id FROM tmp_del_uids)
   OR user_public_key IN (SELECT public_key FROM tmp_del_pkeys)
   OR (@mobile_number IS NOT NULL AND mobile_number = @mobile_number))
  AND (@created_before IS NULL OR created_at < @created_before);

INSERT INTO tmp_del_residual (seq, check_name, remaining)
SELECT 7, 'identity_index leftover', COUNT(*)
FROM user_identity_index
WHERE id IN (SELECT user_identity_id FROM tmp_del_uids)
  AND (@created_before IS NULL OR created_at < @created_before)
  AND (@created_before IS NULL OR (
        NOT EXISTS (SELECT 1 FROM user_keys k WHERE k.user_identity_id = user_identity_index.id AND (k.created_at IS NULL OR k.created_at >= @created_before))
    AND NOT EXISTS (SELECT 1 FROM face_biometrics fb WHERE fb.user_identity_id = user_identity_index.id AND (fb.created_at IS NULL OR fb.created_at >= @created_before))
    AND NOT EXISTS (SELECT 1 FROM document_submissions ds WHERE ds.user_identity_id = user_identity_index.id AND (ds.submitted_at IS NULL OR ds.submitted_at >= @created_before))
    AND NOT EXISTS (SELECT 1 FROM document_analysis_jobs j WHERE j.user_identity_id = user_identity_index.id AND (j.created_at IS NULL OR j.created_at >= @created_before))
  ));

SELECT check_name, remaining FROM tmp_del_residual ORDER BY seq;
DROP TEMPORARY TABLE IF EXISTS tmp_del_residual;

DROP TEMPORARY TABLE IF EXISTS tmp_del_uids;
DROP TEMPORARY TABLE IF EXISTS tmp_del_pkeys;

COMMIT;
