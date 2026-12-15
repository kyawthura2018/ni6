import base64

DEFAULT_MAX_DECODE_BYTES = 25 * 1024 * 1024  # 25 MB


class DecodeBase64:
    @staticmethod
    def decode_base64(base64_str: str, max_bytes: int = DEFAULT_MAX_DECODE_BYTES) -> bytes:
        try:
            if not isinstance(base64_str, str):
                raise ValueError("base64_str must be a string")
            if ";base64," in base64_str:
                base64_str = base64_str.split(";base64,", 1)[1]
            # Bound length BEFORE allocating decoded buffer
            max_encoded_len = ((max_bytes + 2) // 3) * 4 + 64
            if len(base64_str) > max_encoded_len:
                raise ValueError(f"Base64 payload exceeds maximum allowed size ({max_bytes} bytes)")
            content = base64.b64decode(base64_str, validate=True)
            if len(content) > max_bytes:
                raise ValueError(f"Decoded payload exceeds maximum allowed size ({max_bytes} bytes)")
            return content
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Failed to decode or process base64 string: {e}")
