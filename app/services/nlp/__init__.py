"""
NLP services for enhanced text analysis.

Provides:
- Qwen/LLM sentiment analysis
- spaCy named entity extraction
- FinBERT financial crime classification (lazy-loaded)
- Article content extraction (trafilatura)
"""

from app.services.nlp.nlp_service import nlp_service

__all__ = ["nlp_service"]
