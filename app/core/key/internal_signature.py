"""Utility for signing internal server-to-server requests."""

from hashlib import sha256
import secrets
import time
from typing import Dict

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils
from app.core.key.secp256k1 import KeyPair, SECP256K1_ORDER
from app.core.logger import get_logger

logger = get_logger()


class InternalSignature:
    """Handles signing for internal server-to-server communication."""

    @staticmethod
    def create_signature_headers(
        private_key_hex: str,
        public_key_hex: str,
        method: str = "POST",
        path: str = "",
        body_bytes: bytes = b"",
    ) -> Dict[str, str]:
        """
        Create body-bound, nonce-protected ECDSA signature headers for internal API requests.
        """
        timestamp = int(time.time())
        nonce = secrets.token_hex(16)
        body_hash = sha256(body_bytes or b"").hexdigest()
        message = f"internal:{method.upper()}:{path}:{timestamp}:{nonce}:{body_hash}"

        try:
            priv_int = int.from_bytes(bytes.fromhex(private_key_hex), "big")
            sk = ec.derive_private_key(priv_int, ec.SECP256K1())
            der_sig = sk.sign(message.encode("utf-8"), ec.ECDSA(hashes.SHA256()))
            r_int, s_int = utils.decode_dss_signature(der_sig)
            # Canonical low-S
            if s_int > SECP256K1_ORDER // 2:
                s_int = SECP256K1_ORDER - s_int

            r = r_int.to_bytes(32, "big").hex()
            s = s_int.to_bytes(32, "big").hex()

            return {
                "X-Internal-Public-Key": public_key_hex,
                "X-Internal-Timestamp": str(timestamp),
                "X-Internal-Nonce": nonce,
                "X-Internal-Body-SHA256": body_hash,
                "X-Internal-Signature-R": r,
                "X-Internal-Signature-S": s,
            }
        except Exception as e:
            logger.error(f"Failed to create internal signature: {e}")
            raise

    @staticmethod
    def get_server_keys() -> tuple[str, str]:
        """Get server's public and private key pair."""
        keys = KeyPair.generate_secp256k1_keys()
        return keys.public_key, keys.private_key
