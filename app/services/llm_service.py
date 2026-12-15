"""
LLM Service for Vision Document Extraction

Provides integration with Ollama / OpenAI-compatible vision LLM APIs.
"""

import base64
import io
import time
from typing import Dict, Any, Optional
import httpx

from app.config.llm_config import llm_settings
from app.core.logger import get_logger


logger = get_logger()


class LLMService:
    """Service for vision LLM API calls."""

    # Class-level shared client (created on first use)
    _client: Optional[httpx.AsyncClient] = None
    _vision_client: Optional[httpx.AsyncClient] = None
    _client_lock: Optional[Any] = None

    def __init__(self):
        """Initialize the LLM service."""
        self.settings = llm_settings
        self.api_url = self.settings.api_url.rstrip('/')

    @property
    def vision_model(self) -> str:
        """Get the vision model for image-based layout analysis."""
        return getattr(self.settings, 'vision_model', 'qwen2.5-vl:7b')

    @classmethod
    async def _get_client(cls, vision_request: bool = False) -> httpx.AsyncClient:
        """Get or create the shared httpx client."""
        # Use separate client for vision requests with longer timeout
        if vision_request:
            if cls._vision_client is None or cls._vision_client.is_closed:
                timeout = httpx.Timeout(
                    connect=10.0,
                    read=300.0,  # 5 minutes for vision models
                    write=10.0,
                    pool=5.0
                )
                cls._vision_client = httpx.AsyncClient(timeout=timeout)
            return cls._vision_client

        if cls._client is None or cls._client.is_closed:
            timeout = httpx.Timeout(
                connect=10.0,
                read=60.0,
                write=10.0,
                pool=5.0
            )
            cls._client = httpx.AsyncClient(timeout=timeout)
        return cls._client

    @classmethod
    async def close_client(cls):
        """Close the shared client (call on shutdown)."""
        if cls._vision_client is not None and not cls._vision_client.is_closed:
            await cls._vision_client.aclose()
            cls._vision_client = None
        if cls._client is not None and not cls._client.is_closed:
            await cls._client.aclose()
            cls._client = None

    def _detect_image_type(self, image_bytes: bytes) -> str:
        """Detect image type from magic bytes."""
        if image_bytes.startswith(b'\x89PNG'):
            return 'png'
        elif image_bytes.startswith(b'\xff\xd8\xff'):
            return 'jpeg'
        elif image_bytes.startswith(b'GIF87a') or image_bytes.startswith(b'GIF89a'):
            return 'gif'
        elif image_bytes.startswith(b'BM'):
            return 'bmp'
        elif image_bytes.startswith(b'II*\x00') or image_bytes.startswith(b'MM\x00*'):
            return 'tiff'
        else:
            # Default to JPEG for most bank statement images
            return 'jpeg'

    def _convert_pdf_to_image(self, pdf_bytes: bytes) -> bytes:
        """Convert PDF first page to JPEG image for qwen3-vl processing."""
        try:
            import fitz  # PyMuPDF
            from PIL import Image

            pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            if len(pdf_doc) > 0:
                page = pdf_doc[0]
                pix = page.get_pixmap(dpi=150)

                # Convert to PNG first, then to JPEG via PIL for better quality
                img_data = pix.tobytes("png")
                img = Image.open(io.BytesIO(img_data))

                # Convert to RGB for JPEG compatibility
                if img.mode != 'RGB':
                    img = img.convert('RGB')

                # Save as JPEG
                img_byte_arr = io.BytesIO()
                img.save(img_byte_arr, format='JPEG', quality=95)
                result = img_byte_arr.getvalue()

                logger.debug(f"Converted PDF to JPEG image: {len(result)} bytes")
                pdf_doc.close()
                return result
            pdf_doc.close()
            return pdf_bytes
        except Exception as e:
            logger.error(f"Failed to convert PDF to image: {str(e)}")
            return pdf_bytes

    def _ensure_token_budget(self, image_bytes: bytes) -> bytes:
        """
        Prepare image for vision LLM by handling format conversions.

        NOTE: Token-aware sizing is now handled by the preprocessing service.
        This method only handles:
        - PDF to image conversion (for PDF inputs)
        - Color space normalization (CMYK, RGBA, etc. -> RGB)

        The preprocessing service ensures images are already sized correctly
        for the vision LLM token budget (max 1078px for ~6000 tokens with Qwen3.5).

        Args:
            image_bytes: Image bytes (JPEG/PNG/PDF supported)

        Returns:
            Processed image bytes (JPEG format)
        """
        try:
            from PIL import Image

            # Convert PDF to image if needed
            if image_bytes.startswith(b'%PDF'):
                image_bytes = self._convert_pdf_to_image(image_bytes)

            img = Image.open(io.BytesIO(image_bytes))

            # Handle CMYK color space (common in scanned documents)
            if img.mode == 'CMYK':
                logger.info("Converting CMYK image to RGB")
                try:
                    # Convert CMYK to RGB
                    img = img.convert('RGB')
                except Exception as e:
                    logger.error(f"CMYK to RGB conversion failed: {e}")
                    # Fallback: try converting through RGB mode directly
                    img = img.convert('RGB')
            elif img.mode != 'RGB':
                # Handle other color modes (RGBA, L, P, etc.)
                img = img.convert('RGB')

            # Save as JPEG
            output = io.BytesIO()
            img.save(output, format='JPEG', quality=95)
            result = output.getvalue()

            return result

        except ImportError:
            logger.warning("PIL not available, returning original image")
            return image_bytes
        except Exception as e:
            logger.error(f"Failed to prepare image for LLM: {str(e)}")
            return image_bytes

    def _resize_image(self, image_bytes: bytes, max_size: int, quality: int = 85) -> bytes:
        """
        Resize image if it exceeds max_size bytes.

        Args:
            image_bytes: Original image bytes
            max_size: Maximum target size in bytes
            quality: JPEG quality (1-100)

        Returns:
            Resized image bytes
        """
        try:
            from PIL import Image

            # Open image
            img = Image.open(io.BytesIO(image_bytes))

            # Convert to RGB if needed (avoid RGBA mode issues)
            if img.mode in ('RGBA', 'LA', 'P'):
                # Create white background
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                if img.mode in ('RGBA', 'LA'):
                    background.paste(img, mask=img.split()[-1])  # Use alpha channel as mask
                    img = background
                else:
                    img = img.convert('RGB')
            elif img.mode != 'RGB':
                img = img.convert('RGB')

            # Start with original size
            width, height = img.size
            scale_factor = 1.0

            # Calculate scale factor iteratively
            output = io.BytesIO()
            while scale_factor > 0.1:  # Don't scale down more than 90%
                new_width = int(width * scale_factor)
                new_height = int(height * scale_factor)

                if new_width < 100 or new_height < 100:  # Minimum dimensions
                    break

                resized = img.resize((new_width, new_height), Image.LANCZOS)
                output.seek(0)
                output.truncate()
                resized.save(output, format='JPEG', quality=quality, optimize=True)
                result_bytes = output.getvalue()

                if len(result_bytes) <= max_size:
                    logger.info(f"Resized image from {width}x{height} to {new_width}x{new_height}: {len(result_bytes)} bytes")
                    return result_bytes

                # Reduce scale by 10% and try again
                scale_factor -= 0.1

            # If we still can't get it small enough, return last attempt
            logger.warning(f"Could not resize image below {max_size} bytes, returning best effort: {len(result_bytes)} bytes")
            return result_bytes

        except ImportError:
            logger.warning("PIL not available, returning original image")
            return image_bytes
        except Exception as e:
            logger.error(f"Failed to resize image: {str(e)}")
            return image_bytes

    async def call_vision_llm(
        self,
        image_bytes: bytes,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 8000
    ) -> Dict[str, Any]:
        """
        Call vision LLM with image input using Ollama API.

        Args:
            image_bytes: Image data (JPEG/PNG/PDF supported)
            system_prompt: System prompt with instructions
            user_prompt: User prompt with field descriptions
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response

        Returns:
            {
                "content": str,
                "model": str,
                "token_usage": {...},
                "elapsed_ms": int
            }
        """
        start_time = time.time()

        try:
            # Apply token-based image sizing for qwen3.5+ and modern vision LLMs
            # This replaces the old 28-pixel alignment requirement
            processed_bytes = self._ensure_token_budget(image_bytes)

            # Encode to base64
            image_base64 = base64.b64encode(processed_bytes).decode('utf-8')

            # Build Ollama vision API payload
            # Ollama uses 'images' array with base64 strings, not OpenAI's image_url format
            payload = {
                "model": self.vision_model,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                        "images": [image_base64]
                    }
                ],
                "stream": False,
                "think": False,  # Disable thinking mode at top level
                "format": "json",  # Force JSON output from model
                "options": {
                    "temperature": temperature,
                    "num_predict": 1000,  # Limit output to ~1000 tokens to prevent excessive generation
                    "num_ctx": self.settings.num_ctx,  # Use configured context window size (default 8192)
                    "think": False,  # Also disable thinking mode in options
                    "reasoning": False  # Also disable reasoning mode
                }
            }

            # Use vision client with longer timeout
            client = await self._get_client(vision_request=True)

            logger.info(f"Calling vision LLM: {self.vision_model} with image ({len(processed_bytes)} bytes)")

            # Build Ollama API URL
            base_url = self.api_url.replace('/v1', '').replace('/chat/completions', '')
            url = f"{base_url}/api/chat"

            # Call Ollama API with explicit read timeout to interrupt stuck models
            # Using httpx.Timeout to only override read timeout (not connect/write/pool)
            request_timeout = httpx.Timeout(
                connect=10.0,  # Connection timeout
                read=float(self.settings.ollama_vision_read_timeout),  # Read timeout - configurable via LLM_OLLAMA_VISION_READ_TIMEOUT
                write=10.0,    # Write timeout
                pool=5.0        # Pool timeout
            )
            response = await client.post(url, json=payload, timeout=request_timeout)

            elapsed_ms = int((time.time() - start_time) * 1000)

            # Parse response
            response.raise_for_status()
            result = response.json()

            # Log raw response for debugging
            logger.debug("=== RAW OLLAMA VISION RESPONSE ===")
            logger.debug(f"Status: {response.status_code}")
            logger.debug(f"Result keys: {list(result.keys()) if result else 'None'}")
            logger.debug(f"Full result (first 1000 chars): {str(result)[:1000]}")
            logger.debug("=== END RAW OLLAMA VISION RESPONSE ===")

            if result and 'message' in result:
                content = result['message'].get('content', '')

                # If content is empty, check for alternative response fields
                # DO NOT use 'thinking' field as it contains reasoning, not the final answer
                if not content:
                    # Log the full message structure for debugging
                    logger.debug(f"Content field empty. Message keys: {list(result['message'].keys())}")

                    # Check for alternative fields that might contain the actual response
                    # Some models may use 'response', 'output', or other field names
                    for alt_field in ['response', 'output', 'answer', 'result']:
                        if alt_field in result['message']:
                            content = result['message'].get(alt_field, '')
                            if content:
                                logger.debug(f"Using '{alt_field}' field for content")
                                break

                    # If still empty, check if thinking contains JSON (not just reasoning)
                    if not content and 'thinking' in result['message']:
                        thinking_content = result['message'].get('thinking', '')
                        # Only use thinking if it looks like JSON (starts with {)
                        if thinking_content.strip().startswith('{'):
                            content = thinking_content
                            logger.debug("Using 'thinking' field for content (appears to be JSON)")
                        else:
                            logger.warning(
                                "Content and response fields empty. 'thinking' contains non-JSON reasoning. "
                                "Model may not be generating JSON output as expected."
                            )

                logger.debug(f"Extracted content (first 500 chars): {content[:500] if content else 'EMPTY'}")

                # Extract token usage if available
                token_usage = result.get('prompt_eval_count', {})

                logger.info(f"Vision LLM call completed in {elapsed_ms}ms")

                return {
                    "content": content,
                    "model": self.vision_model,
                    "token_usage": token_usage,
                    "elapsed_ms": elapsed_ms
                }
            else:
                logger.error("Unexpected vision LLM response format")
                return {
                    "error": "Unexpected response format from vision LLM",
                    "elapsed_ms": elapsed_ms
                }

        except httpx.HTTPStatusError as e:
            elapsed_ms = int((time.time() - start_time) * 1000)
            # Capture Ollama's error response body for debugging
            error_body = e.response.text[:500] if hasattr(e.response, 'text') else str(e)
            logger.error(f"Vision LLM HTTP {e.response.status_code}: {error_body}")
            return {
                "error": f"HTTP {e.response.status_code}: {error_body}",
                "elapsed_ms": elapsed_ms
            }
        except Exception as e:
            elapsed_ms = int((time.time() - start_time) * 1000)
            logger.error(f"Vision LLM call failed: {str(e)}")
            return {
                "error": str(e),
                "elapsed_ms": elapsed_ms
            }


# Global service instance
llm_service = LLMService()
