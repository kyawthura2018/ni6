from hashlib import sha256
from typing import Tuple

from cryptography.hazmat.primitives.asymmetric import ec
from app.dto import ServerKeyPair

SECP256K1_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
SECP256K1_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F


def _randrange_from_seed_compat(seed: bytes, order: int = SECP256K1_ORDER) -> int:
    """
    Deterministic PRNG matching ecdsa.util.randrange_from_seed__trytryagain so
    existing SEED values derive the exact same secp256k1 private/public keypair
    without importing python-ecdsa.
    """
    if order <= 1:
        raise ValueError("Curve order must be > 1")

    order_bits = order.bit_length()
    total_bytes = order_bits // 8
    extra_bits = order_bits % 8
    lsb_mask = (1 << extra_bits) - 1 if extra_bits else 0

    def _byte_stream():
        counter = 0
        while True:
            # Preserve exact historical seed stringification used by ecdsa.util.PRNG
            for byte in sha256(("prng-%d-%s" % (counter, seed)).encode()).digest():
                yield byte
            counter += 1

    stream = _byte_stream()
    while True:
        prefix = bytes([next(stream) & lsb_mask]) if extra_bits else b""
        body = bytes(next(stream) for _ in range(total_bytes))
        guess = int.from_bytes(prefix + body, "big") + 1
        if 1 <= guess < order:
            return guess


class KeyPair:
    @staticmethod
    def generate_secp256k1_keys() -> ServerKeyPair:
        from app.core.key.seed_generator import GenerateSeed

        seed = GenerateSeed.get_seed_bytes()
        secret_exponent = _randrange_from_seed_compat(seed, SECP256K1_ORDER)

        private_key = ec.derive_private_key(secret_exponent, ec.SECP256K1())
        public_numbers = private_key.public_key().public_numbers()

        private_key_hex = secret_exponent.to_bytes(32, "big").hex()
        public_key_hex = (
            public_numbers.x.to_bytes(32, "big").hex()
            + public_numbers.y.to_bytes(32, "big").hex()
        )
        return ServerKeyPair(
            public_key=public_key_hex,
            private_key=private_key_hex,
            seed=seed.hex(),
        )

    @staticmethod
    def generate_ephemeral_secp256k1_keys() -> Tuple[str, str]:
        """Generate a fresh CSPRNG ephemeral secp256k1 (private_hex, public_hex) pair."""
        private_key = ec.generate_private_key(ec.SECP256K1())
        secret_exponent = private_key.private_numbers().private_value
        public_numbers = private_key.public_key().public_numbers()
        private_key_hex = secret_exponent.to_bytes(32, "big").hex()
        public_key_hex = (
            public_numbers.x.to_bytes(32, "big").hex()
            + public_numbers.y.to_bytes(32, "big").hex()
        )
        return private_key_hex, public_key_hex
