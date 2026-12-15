import base64
import binascii
import os

from dotenv import load_dotenv

load_dotenv(override=False)  # Don't override command-line env vars


class GenerateSeed:
    MIN_SEED_BYTES = 16

    @staticmethod
    def get_seed() -> str:
        seed = os.getenv("SEED")
        if not seed or not seed.strip():
            raise ValueError(
                "SEED environment variable is not set. "
                "Please set SEED in your .env file for deterministic key generation. "
                "Job routing requires consistent keys across server restarts."
            )
        return seed.strip()

    @classmethod
    def get_seed_bytes(cls) -> bytes:
        """
        Decode SEED into raw bytes, supporting both standard and URL-safe base64
        (with or without '=' padding), while enforcing a minimum entropy length.
        """
        seed_str = cls.get_seed()
        seed_bytes: bytes

        if any(ch in seed_str for ch in ("-", "_")):
            padded = seed_str + "=" * (-len(seed_str) % 4)
            try:
                seed_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
            except (ValueError, binascii.Error):
                seed_bytes = seed_str.encode("utf-8")
        else:
            padded = seed_str + "=" * (-len(seed_str) % 4)
            try:
                seed_bytes = base64.b64decode(padded.encode("ascii"), validate=True)
            except (ValueError, binascii.Error):
                seed_bytes = seed_str.encode("utf-8")

        if len(seed_bytes) < cls.MIN_SEED_BYTES:
            raise ValueError(
                f"SEED must decode to at least {cls.MIN_SEED_BYTES} bytes of entropy "
                f"(got {len(seed_bytes)} bytes; 32 random bytes recommended)."
            )

        return seed_bytes
