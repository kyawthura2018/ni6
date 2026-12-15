try:
    from pydantic import BaseSettings, Field
except ImportError:
    from pydantic_settings import BaseSettings
    from pydantic import Field
from typing import Optional


class LLMSettings(BaseSettings):
    """LLM API configuration settings for prompt generation"""

    # API Connection Settings
    # Empty means no LLM server is configured: the instance runs in shadow-only
    # mode (stores replicated jobs, waits for results from the processing server)
    api_url: str = Field(
        "",
        description="LLM API base URL (e.g., http://gpu-host:1177/v1 for Ollama). Empty = no LLM server configured"
    )

    # API Credentials
    api_key: str = Field(
        default="",
        description="API key for LLM service"
    )

    # Model Configuration
    model: str = Field(
        "",
        description="LLM model to use for prompt generation (e.g., mistral:latest, llama3:latest for Ollama)"
    )

    # Text-Only Model Configuration (for coordinate prediction from OCR blocks)
    text_model: str = Field(
        "llama3.2:3b",
        description="Text-only LLM model for coordinate prediction from OCR blocks (e.g., llama3.2:3b, mistral:7b)"
    )

    # Text Layout Analysis Settings
    enable_text_layout_analysis: bool = Field(
        True,
        description="Enable text-only layout analysis with OCR blocks"
    )

    # Vision Model Configuration (for direct image analysis)
    # RECOMMENDED: Use qwen2.5-vl:7b for better JSON output compliance
    # qwen3-vl:2b has issues with JSON-only output mode
    vision_model: str = Field(
        "qwen2.5-vl:7b",
        description="Vision model for direct image-based layout analysis (e.g., qwen2.5-vl:7b, qwen3-vl:7b). Note: qwen3-vl:2b has JSON output issues."
    )

    enable_vision_layout_analysis: bool = Field(
        True,
        description="Enable vision-based layout analysis with image input"
    )

    # Generation Configuration
    temperature: float = Field(
        0.3,
        description="Sampling temperature (0.0-1.0), lower for more deterministic output"
    )

    max_tokens: int = Field(
        4000,
        description="Maximum tokens in completion response"
    )

    # Context Window Configuration
    num_ctx: int = Field(
        8192,
        description="Context window size for vision models (input + output tokens)"
    )

    timeout: int = Field(
        60,
        description="API timeout in seconds"
    )

    ollama_vision_read_timeout: int = Field(
        60,
        description="Read timeout for Ollama vision API calls in seconds (adjust based on testing)"
    )

    # Retry Configuration
    max_retries: int = Field(
        3,
        description="Maximum number of retry attempts for failed API calls"
    )

    retry_delay: float = Field(
        1.0,
        description="Delay between retries in seconds"
    )

    # Spatial Layout Analysis Settings
    enable_spatial_layout: bool = Field(
        False,
        description="Enable spatial layout analysis with vision models (may not work with all Ollama setups)"
    )

    # Qwen3-VL Direct Extraction Settings
    enable_qwen_direct_extraction: bool = Field(
        True,
        description="Enable Qwen3-VL direct extraction for bank statements"
    )

    qwen_extraction_temperature: float = Field(
        0.3,
        description="Sampling temperature for Qwen3-VL direct extraction (0.0-1.0)"
    )

    qwen_extraction_max_tokens: int = Field(
        8000,
        description="Maximum tokens in Qwen3-VL extraction response"
    )

    qwen_confidence_threshold: float = Field(
        0.70,
        description="Minimum confidence threshold for accepting Qwen3-VL extracted fields (0.0-1.0)"
    )

    model_config = {
        "env_prefix": "LLM_",
        "env_file": ".env",
        "extra": "ignore"
    }


# Global settings instance
llm_settings = LLMSettings()


def is_llm_server_configured() -> bool:
    """
    True if an LLM server URL is explicitly configured (env var or .env file).

    Instances with an LLM server act as processing origins: they process the
    documents they receive and replicate job records + results to peers.
    Instances without one are shadow-only: they store replicated jobs and
    wait for the result push from the processing server.
    """
    return bool(llm_settings.api_url and llm_settings.api_url.strip())
