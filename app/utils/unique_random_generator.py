import secrets
from typing import Optional


class UniqueRandomGenerator:
    def generate_random_number(
        self,
        length: int,
        allowed_digits: Optional[str] = None,
    ) -> str:
        """
        Generate a cryptographically random number string from allowed digits.
        """
        if allowed_digits is None:
            allowed_digits = "0123456789"

        if not allowed_digits:
            raise ValueError("allowed_digits cannot be empty")

        if length <= 0:
            raise ValueError("length must be positive")

        return "".join(secrets.choice(allowed_digits) for _ in range(length))
