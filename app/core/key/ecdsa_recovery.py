from hashlib import sha256
import threading
import time
from typing import Dict, List, Optional, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils
from app.core.key.secp256k1 import SECP256K1_ORDER, SECP256K1_P
from app.core.logger import get_logger

logger = get_logger()

SECP256K1_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
SECP256K1_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8


def _ec_add(
    p1: Optional[Tuple[int, int]], p2: Optional[Tuple[int, int]]
) -> Optional[Tuple[int, int]]:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % SECP256K1_P == 0:
            return None
        lam = ((3 * x1 * x1) * pow(2 * y1, -1, SECP256K1_P)) % SECP256K1_P
    else:
        lam = ((y2 - y1) * pow(x2 - x1, -1, SECP256K1_P)) % SECP256K1_P
    x3 = (lam * lam - x1 - x2) % SECP256K1_P
    y3 = (lam * (x1 - x3) - y1) % SECP256K1_P
    return x3, y3


def _ec_mul(k: int, pt: Tuple[int, int]) -> Optional[Tuple[int, int]]:
    k %= SECP256K1_ORDER
    if k == 0:
        return None
    res: Optional[Tuple[int, int]] = None
    cur: Optional[Tuple[int, int]] = pt
    while k > 0:
        if k & 1:
            res = _ec_add(res, cur)
        cur = _ec_add(cur, cur)
        k >>= 1
    return res


def _parse_public_key(public_key: str) -> ec.EllipticCurvePublicKey:
    clean = public_key.strip()
    if clean.startswith("04") and len(clean) == 130:
        clean = clean[2:]
    pub_bytes = bytes.fromhex(clean)
    if len(pub_bytes) != 64:
        raise ValueError("Public key must be 64 raw bytes (128 hex chars)")
    return ec.EllipticCurvePublicKey.from_encoded_point(
        ec.SECP256K1(), b"\x04" + pub_bytes
    )


class SignatureReplayGuard:
    """In-memory bounded replay guard keyed by normalized (public_key, message, r, low_s)."""

    def __init__(self, max_entries: int = 50_000):
        self._max_entries = max_entries
        self._seen: Dict[Tuple[str, str, int, int], float] = {}
        self._lock = threading.Lock()

    def check_and_record(
        self,
        public_key: str,
        message: str,
        r: str,
        s: str,
        ttl_seconds: int = 360,
    ) -> bool:
        try:
            r_int = int.from_bytes(bytes.fromhex(r), "big")
            s_int = int.from_bytes(bytes.fromhex(s), "big")
        except ValueError:
            return False

        # Normalize high-S malleability (r, s) and (r, n - s) to a single key
        s_norm = min(s_int, SECP256K1_ORDER - s_int)
        token = (public_key.lower(), message, r_int, s_norm)
        now = time.monotonic()

        with self._lock:
            expired = [k for k, exp in self._seen.items() if exp <= now]
            for k in expired:
                del self._seen[k]

            if token in self._seen:
                return False

            if len(self._seen) >= self._max_entries:
                oldest_key = min(self._seen, key=self._seen.__getitem__)
                del self._seen[oldest_key]

            self._seen[token] = now + ttl_seconds
            return True

    def clear(self) -> None:
        with self._lock:
            self._seen.clear()


signature_replay_guard = SignatureReplayGuard()


class ECDSARecovery:
    """ECDSA signature verification and public key recovery backed by OpenSSL cryptography."""

    @staticmethod
    def recover_all_public_keys_from_signature(
        message: str,
        r: str,
        s: str,
    ) -> List[str]:
        """
        Recover all mathematically valid candidate secp256k1 public keys (up to 4)
        for an ECDSA (r, s) signature over SHA-256(message).
        """
        try:
            r_int = int.from_bytes(bytes.fromhex(r), "big")
            s_int = int.from_bytes(bytes.fromhex(s), "big")
        except ValueError as e:
            raise ValueError(f"Public key recovery failed: {e}") from e

        if not (1 <= r_int < SECP256K1_ORDER and 1 <= s_int < SECP256K1_ORDER):
            return []

        z = int.from_bytes(sha256(message.encode("utf-8")).digest(), "big") % SECP256K1_ORDER
        r_inv = pow(r_int, -1, SECP256K1_ORDER)
        z_g = _ec_mul(z, (SECP256K1_GX, SECP256K1_GY))
        neg_z_g = (z_g[0], (-z_g[1]) % SECP256K1_P) if z_g else None

        candidates: List[str] = []
        for x in (r_int, r_int + SECP256K1_ORDER):
            if x >= SECP256K1_P:
                continue
            y_sq = (pow(x, 3, SECP256K1_P) + 7) % SECP256K1_P
            y_even = pow(y_sq, (SECP256K1_P + 1) // 4, SECP256K1_P)
            if (y_even * y_even) % SECP256K1_P != y_sq:
                continue

            for y_cand in (y_even, (-y_even) % SECP256K1_P):
                s_r = _ec_mul(s_int, (x, y_cand))
                diff = _ec_add(s_r, neg_z_g)
                q = _ec_mul(r_inv, diff) if diff else None
                if q is None:
                    continue
                pub_hex = q[0].to_bytes(32, "big").hex() + q[1].to_bytes(32, "big").hex()
                if pub_hex not in candidates and ECDSARecovery.verify_signature(
                    message=message, r=r, s=s, public_key=pub_hex
                ):
                    candidates.append(pub_hex)

        return candidates

    @staticmethod
    def recover_public_key_from_signature(
        message: str,
        r: str,
        s: str,
    ) -> Optional[str]:
        """Recover the first valid candidate secp256k1 public key from an ECDSA signature."""
        candidates = ECDSARecovery.recover_all_public_keys_from_signature(message, r, s)
        return candidates[0] if candidates else None

    @staticmethod
    def verify_signature(
        message: str,
        r: str,
        s: str,
        public_key: str,
        require_low_s: bool = False,
    ) -> bool:
        """
        Verify ECDSA (SHA-256) signature against a known secp256k1 public key
        using constant-time OpenSSL bindings.
        """
        try:
            r_int = int.from_bytes(bytes.fromhex(r), "big")
            s_int = int.from_bytes(bytes.fromhex(s), "big")

            if not (1 <= r_int < SECP256K1_ORDER and 1 <= s_int < SECP256K1_ORDER):
                return False
            if require_low_s and s_int > SECP256K1_ORDER // 2:
                return False

            vk = _parse_public_key(public_key)
            der_sig = utils.encode_dss_signature(r_int, s_int)
            vk.verify(der_sig, message.encode("utf-8"), ec.ECDSA(hashes.SHA256()))
            return True

        except (InvalidSignature, ValueError, TypeError) as e:
            logger.debug(f"ECDSA signature verification failed: {type(e).__name__}")
            return False
        except Exception as e:
            logger.debug(f"ECDSA signature verification error: {type(e).__name__}")
            return False
