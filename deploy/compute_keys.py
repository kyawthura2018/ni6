#!/usr/bin/env python3
"""
Compute public keys from seeds for internal API authentication.

This script outputs bash variable assignments for:
- GENERATED_SEEDS: Array of base64-encoded seeds
- GENERATED_PUBLIC_KEYS: Array of hex-encoded public keys

Usage:
    eval $(poetry run python3 deploy/compute_keys.py)
"""

import base64
import secrets
from cryptography.hazmat.primitives.asymmetric import ec
from app.core.key.secp256k1 import SECP256K1_ORDER, _randrange_from_seed_compat


def generate_random_seed_and_public_key() -> tuple[str, str]:
    """
    Generate a random seed and compute its public key.

    Returns:
        Tuple of (base64_seed, hex_public_key)
    """
    seed_bytes = secrets.token_bytes(32)
    seed_b64 = base64.b64encode(seed_bytes).decode("ascii")

    secret_exponent = _randrange_from_seed_compat(seed_bytes, SECP256K1_ORDER)
    private_key = ec.derive_private_key(secret_exponent, ec.SECP256K1())
    pub_nums = private_key.public_key().public_numbers()
    public_key_hex = (
        pub_nums.x.to_bytes(32, "big").hex() + pub_nums.y.to_bytes(32, "big").hex()
    )

    return seed_b64, public_key_hex


def main():
    """Generate seeds and keys for 3 instances and output bash variables."""
    seeds = []
    public_keys = []

    for _ in range(3):
        seed, pub_key = generate_random_seed_and_public_key()
        seeds.append(seed)
        public_keys.append(pub_key)

    print(f'GENERATED_SEEDS="{" ".join(seeds)}"')
    print(f'GENERATED_PUBLIC_KEYS="{" ".join(public_keys)}"')


if __name__ == "__main__":
    main()
