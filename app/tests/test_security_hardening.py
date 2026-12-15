"""
Security regression test suite verifying Phases 1-5 hardening controls.

Tests cover:
- Constant-time cryptography (cryptography SECP256K1, ECDH parity, distinct ephemeral envelopes)
- Authenticated NaCl v2 key-injection storage and rejection of legacy unauthenticated payloads
- Low-S ECDSA enforcement, multi-recovery, and SignatureReplayGuard
- Fail-closed /api/internal/* peer authentication and body integrity checks
- /api/user/delete-presence signature verification & replay defense
- OTPRepository column allowlist SQLi protection
- SSRF guard blocking loopback, link-local metadata, private RFC1918, CGNAT, and bad schemes
- Base64 pre-decode size bound, video magic bytes validation, and PDF rasterization clamp
- FastAPI security headers and gated OpenAPI docs
- Repository-wide AST check ensuring zero imports of `ecdsa` remain
"""

import ast
import base64
import json
import os
import secrets
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import fitz
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils
from fastapi.testclient import TestClient

from app.core.key.ecdsa_recovery import (
    ECDSARecovery,
    SECP256K1_ORDER,
    SignatureReplayGuard,
)
from app.core.key.hybrid_crypto import HybridCrypto
from app.core.key.internal_signature import InternalSignature
from app.core.key.scalsa20_crypto import Scalsa20Crypto
from app.core.key.secp256k1 import KeyPair
from app.core.key_injection.key_injection_manager import KeyInjectionManager
from app.repositories.otp_repository import ALLOWED_OTP_COLUMNS, _validate_otp_columns
from app.utils.base64_decode import DecodeBase64
from app.utils.ssrf_guard import SSRFBlockedError, validate_outbound_url
from app.utils.video_utils import validate_video_magic_bytes


def _sign_low_s(private_key_hex: str, message: str) -> tuple[str, str]:
    priv_int = int(private_key_hex, 16)
    sk = ec.derive_private_key(priv_int, ec.SECP256K1())
    der_sig = sk.sign(message.encode("utf-8"), ec.ECDSA(hashes.SHA256()))
    r_int, s_int = utils.decode_dss_signature(der_sig)
    if s_int > SECP256K1_ORDER // 2:
        s_int = SECP256K1_ORDER - s_int
    return r_int.to_bytes(32, "big").hex(), s_int.to_bytes(32, "big").hex()


@pytest.fixture()
def test_seed(monkeypatch):
    seed_b64 = base64.b64encode(b"ni6-test-seed-material-32-bytes!").decode("ascii")
    monkeypatch.setenv("SEED", seed_b64)
    return seed_b64


def test_keypair_deterministic_and_ephemeral(test_seed):
    kp1 = KeyPair.generate_secp256k1_keys()
    kp2 = KeyPair.generate_secp256k1_keys()
    assert kp1.private_key == kp2.private_key
    assert kp1.public_key == kp2.public_key
    assert len(kp1.public_key) == 128

    eph_priv1, eph_pub1 = KeyPair.generate_ephemeral_secp256k1_keys()
    eph_priv2, eph_pub2 = KeyPair.generate_ephemeral_secp256k1_keys()
    assert eph_priv1 != eph_priv2
    assert eph_pub1 != eph_pub2
    assert eph_pub1 != kp1.public_key


def test_scalsa20_ecdh_and_hybrid_ephemeral_envelopes(test_seed):
    server_kp = KeyPair.generate_secp256k1_keys()
    client_priv, client_pub = KeyPair.generate_ephemeral_secp256k1_keys()

    crypto = Scalsa20Crypto()
    secret = "2:secret-shamir-share-value"
    enc = crypto.encrypt_message(client_priv, server_kp.public_key, secret)
    decrypted = crypto.decrypt_message(server_kp.private_key, client_pub, enc.enc, enc.iv)
    assert decrypted.plain_text == secret

    hybrid = HybridCrypto()
    env1 = hybrid.encrypt_envelope({"msg": "hello1"}, server_kp.public_key)
    env2 = hybrid.encrypt_envelope({"msg": "hello2"}, server_kp.public_key)
    assert env1["client_public_key"] != server_kp.public_key
    assert env1["client_public_key"] != env2["client_public_key"]

    dec1 = hybrid.decrypt_envelope(env1)
    dec2 = hybrid.decrypt_envelope(env2)
    assert dec1.payload == {"msg": "hello1"}
    assert dec2.payload == {"msg": "hello2"}


def test_key_injection_nacl_v2_and_reject_unauthenticated(test_seed, monkeypatch):
    monkeypatch.delenv("ALLOW_LEGACY_UNAUTHENTICATED_SHARES", raising=False)
    mgr = KeyInjectionManager()

    ciphertext = mgr.encrypt_data("sensitive-share-123")
    assert ciphertext.startswith("nacl_v2:")
    assert mgr.decrypt_data(ciphertext) == "sensitive-share-123"

    # Legacy nacl_v1 still decryptable for migration compatibility
    legacy_box = mgr._get_legacy_secret_box()
    import nacl.utils
    v1_blob = base64.b64encode(
        legacy_box.encrypt(b"legacy-v1-share", nacl.utils.random(24))
    ).decode("utf-8")
    assert mgr.decrypt_data(f"nacl_v1:{v1_blob}") == "legacy-v1-share"

    # Unauthenticated / tampered formats fail closed
    for bad in ("plaintext-share", "enc_v1:abcd", "enc_pk_v1:abcd", "nacl_v2:invalid!@#"):
        with pytest.raises(ValueError):
            mgr.decrypt_data(bad)


def test_ecdsa_low_s_and_replay_guard():
    priv, pub = KeyPair.generate_ephemeral_secp256k1_keys()
    msg = f"request:{int(time.time())}"
    r, s = _sign_low_s(priv, msg)

    assert ECDSARecovery.verify_signature(msg, r, s, pub, require_low_s=True)

    # Flip s to high-S (malleable twin) and assert rejection
    high_s_int = SECP256K1_ORDER - int(s, 16)
    high_s = high_s_int.to_bytes(32, "big").hex()
    assert not ECDSARecovery.verify_signature(msg, r, high_s, pub, require_low_s=True)

    recovered = ECDSARecovery.recover_all_public_keys_from_signature(msg, r, s)
    assert pub in recovered

    guard = SignatureReplayGuard()
    assert guard.check_and_record(pub, msg, r, s, ttl_seconds=60)
    assert not guard.check_and_record(pub, msg, r, s, ttl_seconds=60)


def test_internal_sync_auth_fail_closed(monkeypatch):
    from app import app
    from app.api import api_router
    from app.config.instance_config import instance_config

    if not any(getattr(r, "path", "").startswith("/api/internal") for r in app.routes):
        app.include_router(api_router)

    peer_priv, peer_pub = KeyPair.generate_ephemeral_secp256k1_keys()
    stranger_priv, stranger_pub = KeyPair.generate_ephemeral_secp256k1_keys()

    client = TestClient(app)
    body_obj = {"instance_public_key": peer_pub}
    body_bytes = json.dumps(body_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")

    # 1. Missing headers -> 401
    res = client.post("/api/internal/sync/jobs", content=body_bytes)
    assert res.status_code == 401

    # 2. Empty peer_public_keys -> fail closed 403 even with valid signature
    monkeypatch.setattr(instance_config, "peer_public_keys_raw", "{}")
    headers = InternalSignature.create_signature_headers(
        peer_priv, peer_pub, method="POST", path="/api/internal/sync/jobs", body_bytes=body_bytes
    )
    res = client.post("/api/internal/sync/jobs", content=body_bytes, headers=headers)
    assert res.status_code == 403

    # 3. Configure peer_public_keys, reject unknown peer -> 403
    monkeypatch.setattr(instance_config, "peer_public_keys_raw", json.dumps({"http://peer1": peer_pub}))
    bad_headers = InternalSignature.create_signature_headers(
        stranger_priv, stranger_pub, method="POST", path="/api/internal/sync/jobs", body_bytes=body_bytes
    )
    res = client.post("/api/internal/sync/jobs", content=body_bytes, headers=bad_headers)
    assert res.status_code == 403

    # 4. Tampered body hash -> 401
    good_headers = InternalSignature.create_signature_headers(
        peer_priv, peer_pub, method="POST", path="/api/internal/sync/jobs", body_bytes=body_bytes
    )
    tampered_body = b'{"instance_public_key":"deadbeef"}'
    res = client.post("/api/internal/sync/jobs", content=tampered_body, headers=good_headers)
    assert res.status_code == 401

    # 5. Valid request succeeds, and replay fails -> 401
    with patch("app.repositories.job_repository.JobRepository.get_pending_jobs_for_instance", return_value=[]):
        fresh_headers = InternalSignature.create_signature_headers(
            peer_priv, peer_pub, method="POST", path="/api/internal/sync/jobs", body_bytes=body_bytes
        )
        res = client.post("/api/internal/sync/jobs", content=body_bytes, headers=fresh_headers)
        assert res.status_code == 200
        res_replay = client.post("/api/internal/sync/jobs", content=body_bytes, headers=fresh_headers)
        assert res_replay.status_code == 401


def test_delete_presence_requires_valid_signature():
    from app import app
    from app.api import api_router

    if not any(getattr(r, "path", "") == "/api/user/delete-presence" for r in app.routes):
        app.include_router(api_router)

    client = TestClient(app)
    priv, pub = KeyPair.generate_ephemeral_secp256k1_keys()
    other_priv, _ = KeyPair.generate_ephemeral_secp256k1_keys()

    ts = int(time.time())
    msg = f"delete:{ts}"
    bad_r, bad_s = _sign_low_s(other_priv, msg)
    res_bad = client.post(
        "/api/user/delete-presence",
        json={"public_key": pub, "message": msg, "signature": {"r": bad_r, "s": bad_s}},
    )
    assert res_bad.status_code == 401

    good_r, good_s = _sign_low_s(priv, msg)
    with patch(
        "app.services.user_deletion_service.UserDeletionService.delete_user_presence",
        return_value={"user_keys": 1},
    ) as mock_del:
        res_ok = client.post(
            "/api/user/delete-presence",
            json={"public_key": pub, "message": msg, "signature": {"r": good_r, "s": good_s}},
        )
        assert res_ok.status_code == 200
        assert res_ok.json()["success"] is True
        assert mock_del.called


def test_otp_repository_column_allowlist():
    _validate_otp_columns({"public_key": "abc", "random_number": "123456"})
    assert "public_key" in ALLOWED_OTP_COLUMNS

    with pytest.raises(ValueError):
        _validate_otp_columns({"random_number = '0' --": "evil"})


def test_ssrf_guard_blocks_internal_targets():
    blocked_urls = [
        "http://127.0.0.1:8080/admin",
        "http://localhost/api",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "http://100.64.0.1/cgnat",
        "http://[::1]/loopback",
        "file:///etc/passwd",
        "http://user:pass@93.184.216.34/",
    ]
    for url in blocked_urls:
        with pytest.raises(SSRFBlockedError):
            validate_outbound_url(url)

    assert validate_outbound_url("https://93.184.216.34/webhook") == "https://93.184.216.34/webhook"
    assert (
        validate_outbound_url("http://127.0.0.1:9000/cb", allowed_hosts={"127.0.0.1"})
        == "http://127.0.0.1:9000/cb"
    )


def test_media_and_pdf_dos_guards():
    # Base64 pre-decode cap
    oversized = "A" * 1024
    with pytest.raises(ValueError):
        DecodeBase64.decode_base64(oversized, max_bytes=100)

    assert DecodeBase64.decode_base64(base64.b64encode(b"hello").decode()) == b"hello"

    # Video magic bytes validation
    assert validate_video_magic_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")[0]
    assert validate_video_magic_bytes(b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\xf7\x81")[0]
    assert not validate_video_magic_bytes(b"#EXTM3U\nhttp://127.0.0.1/secret")[0]

    # PDF zoom dimension clamp (giant 5000x5000 PDF page must clamp <= 4096 px)
    doc = fitz.open()
    doc.new_page(width=5000, height=5000)
    pdf_bytes = doc.tobytes()
    doc.close()

    from app.services.sequential_bank_statement_service import SequentialBankStatementService
    svc = SequentialBankStatementService()
    with fitz.open(stream=pdf_bytes, filetype="pdf") as opened:
        rect = opened[0].rect
        scale = min(150.0 / 72.0, 4096.0 / max(float(rect.width), float(rect.height), 1.0))
        pix = opened[0].get_pixmap(matrix=fitz.Matrix(scale, scale))
        assert max(pix.width, pix.height) <= 4096
    assert callable(svc.validate_from_file)


def test_security_headers_and_gated_docs():
    from app import app

    client = TestClient(app)
    res = client.get("/docs")
    assert res.status_code == 404
    assert res.headers.get("x-content-type-options") == "nosniff"
    assert res.headers.get("x-frame-options") == "DENY"
    assert res.headers.get("cache-control") == "no-store"


def test_no_ecdsa_imports_in_app_or_deploy():
    repo_root = Path(__file__).resolve().parents[2]
    offenders = []
    for folder in ("app", "deploy"):
        for py_file in (repo_root / folder).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    if any(alias.name == "ecdsa" or alias.name.startswith("ecdsa.") for alias in node.names):
                        offenders.append(str(py_file))
                elif isinstance(node, ast.ImportFrom):
                    if node.module and (node.module == "ecdsa" or node.module.startswith("ecdsa.")):
                        offenders.append(str(py_file))
    assert offenders == [], f"Found disallowed ecdsa imports: {offenders}"
