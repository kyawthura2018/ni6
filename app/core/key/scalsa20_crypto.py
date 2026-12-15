import base64
from dataclasses import dataclass
from typing import Tuple, Union, Optional

from Crypto.Cipher import Salsa20
from cryptography.hazmat.primitives.asymmetric import ec
from app.core.key.secp256k1 import SECP256K1_ORDER, SECP256K1_P
from app.dto import DecryptedMessageData, EncryptedMessageData


@dataclass
class KeyValidationError(ValueError):
    message: str


def _ec_point_add(
    p1: Optional[Tuple[int, int]],
    p2: Optional[Tuple[int, int]],
) -> Optional[Tuple[int, int]]:
    """Affine point addition on secp256k1 (y^2 = x^3 + 7 mod p)."""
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


def _ec_scalar_mult(k: int, point: Tuple[int, int]) -> Tuple[int, int]:
    """Scalar multiplication k * point on secp256k1 (used for ephemeral-key IV Y-coord)."""
    result: Optional[Tuple[int, int]] = None
    addend: Optional[Tuple[int, int]] = point
    while k > 0:
        if k & 1:
            result = _ec_point_add(result, addend)
        addend = _ec_point_add(addend, addend)
        k >>= 1
    if result is None:
        raise KeyValidationError("Shared secret point is at infinity")
    return result


class Scalsa20Crypto:
    SECRET_KEY_LENGTH = 32
    IV_LENGTH = 8

    def _get_keys(
        self, private_hex: str, public_hex: str
    ) -> Tuple[ec.EllipticCurvePrivateKey, ec.EllipticCurvePublicKey]:
        try:
            priv_bytes = bytes.fromhex(private_hex)
            if len(priv_bytes) != 32:
                raise KeyValidationError("Invalid private key length")
            priv_int = int.from_bytes(priv_bytes, "big")
            if not (1 <= priv_int < SECP256K1_ORDER):
                raise KeyValidationError("Private key out of curve order range")
            private_key = ec.derive_private_key(priv_int, ec.SECP256K1())

            clean_pub = public_hex[2:] if public_hex.startswith("04") and len(public_hex) == 130 else public_hex
            pub_bytes = bytes.fromhex(clean_pub)
            if len(pub_bytes) != 64:
                raise KeyValidationError("Invalid public key length (expected 64 raw bytes)")
            public_key = ec.EllipticCurvePublicKey.from_encoded_point(
                ec.SECP256K1(), b"\x04" + pub_bytes
            )
            return private_key, public_key
        except KeyValidationError:
            raise
        except (ValueError, TypeError) as e:
            raise KeyValidationError(f"Invalid key format: {e}")

    def _derive_shared_key_constant_time(
        self, private_key: ec.EllipticCurvePrivateKey, public_key: ec.EllipticCurvePublicKey
    ) -> bytes:
        try:
            return private_key.exchange(ec.ECDH(), public_key)[:self.SECRET_KEY_LENGTH]
        except Exception as e:
            raise KeyValidationError(f"Failed to derive shared secret: {e}")

    def _derive_shared_secret(
        self, private_key: ec.EllipticCurvePrivateKey, public_key: ec.EllipticCurvePublicKey
    ) -> Tuple[bytes, bytes]:
        try:
            secret_key = self._derive_shared_key_constant_time(private_key, public_key)
            priv_int = private_key.private_numbers().private_value
            pub_nums = public_key.public_numbers()
            x_val, y_val = _ec_scalar_mult(priv_int, (pub_nums.x, pub_nums.y))
            iv = y_val.to_bytes(32, "big")[:self.IV_LENGTH]
            if x_val.to_bytes(32, "big") != secret_key:
                raise KeyValidationError("ECDH coordinate mismatch")
            return secret_key, iv
        except KeyValidationError:
            raise
        except Exception as e:
            raise KeyValidationError(f"Failed to derive shared secret: {e}")

    def encrypt_message(
        self, private_hex: str, public_hex: str, message: Union[str, bytes]
    ) -> EncryptedMessageData:
        private_key, public_key = self._get_keys(private_hex, public_hex)
        secret_key, iv = self._derive_shared_secret(private_key, public_key)

        if isinstance(message, str):
            message = message.encode("utf-8")

        cipher = Salsa20.new(key=secret_key, nonce=iv)
        ciphertext = cipher.encrypt(message)

        return EncryptedMessageData(
            enc=base64.b64encode(ciphertext).decode("utf-8"),
            iv=base64.b64encode(iv).decode("utf-8"),
        )

    def decrypt_message(
        self,
        private_hex: str,
        public_hex: str,
        b64_encrypted: str,
        b64_iv: Optional[str] = None,
    ) -> DecryptedMessageData:
        plaintext = self.decrypt_bytes(private_hex, public_hex, b64_encrypted, b64_iv)
        return DecryptedMessageData(plain_text=plaintext.decode("utf-8"))

    def decrypt_bytes(
        self,
        private_hex: str,
        public_hex: str,
        b64_encrypted: str,
        b64_iv: Optional[str] = None,
    ) -> bytes:
        """
        Decrypt message and return raw bytes using constant-time OpenSSL ECDH when IV is supplied.
        """
        private_key, public_key = self._get_keys(private_hex, public_hex)

        if b64_iv:
            iv = base64.b64decode(b64_iv)
            secret_key = self._derive_shared_key_constant_time(private_key, public_key)
        else:
            secret_key, iv = self._derive_shared_secret(private_key, public_key)

        cipher = Salsa20.new(key=secret_key, nonce=iv)
        ciphertext = base64.b64decode(b64_encrypted)
        return cipher.decrypt(ciphertext)

    @staticmethod
    def encrypt_message_static(
        private_hex: str, public_hex: str, message: Union[str, bytes]
    ) -> EncryptedMessageData:
        return Scalsa20Crypto().encrypt_message(private_hex, public_hex, message)

    @staticmethod
    def decrypt_message_static(
        private_hex: str,
        public_hex: str,
        b64_encrypted: str,
        b64_iv: Optional[str] = None,
    ) -> DecryptedMessageData:
        return Scalsa20Crypto().decrypt_message(private_hex, public_hex, b64_encrypted, b64_iv)
