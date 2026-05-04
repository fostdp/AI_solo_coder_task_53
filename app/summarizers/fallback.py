from typing import Optional, List
import logging

from app.summarizers.base import BaseSummarizer
from app.summarizers.extractive import ExtractiveSummarizer
from app.summarizers.hf_api import HFApiSummarizer
from app.summarizers.local_model import LocalModelSummarizer
from app.config import settings

logger = logging.getLogger(__name__)


class FallbackSummarizer(BaseSummarizer):

    def __init__(
        self,
        primary_summarizer: Optional[BaseSummarizer] = None,
        fallback_summarizer: Optional[BaseSummarizer] = None,
        enable_fallback: bool = True
    ):
        self.enable_fallback = enable_fallback or settings.SUMMARIZER_FALLBACK_ENABLED
        self._primary: Optional[BaseSummarizer] = None
        self._fallback: Optional[BaseSummarizer] = None
        self._primary_available: Optional[bool] = None
        self._used_fallback = False

        if primary_summarizer:
            self._primary = primary_summarizer
        else:
            self._primary = self._auto_select_primary()

        if fallback_summarizer:
            self._fallback = fallback_summarizer
        else:
            self._fallback = ExtractiveSummarizer()

    def _auto_select_primary(self) -> Optional[BaseSummarizer]:
        if settings.LOCAL_MODEL_NAME:
            try:
                summarizer = LocalModelSummarizer()
                if summarizer.is_available():
                    return summarizer
            except Exception:
                pass

        if settings.HF_API_TOKEN or settings.HF_API_URL:
            try:
                summarizer = HFApiSummarizer()
                return summarizer
            except Exception:
                pass

        return None

    @property
    def algorithm_name(self) -> str:
        if self._used_fallback or not self.is_primary_available():
            return self._fallback.algorithm_name if self._fallback else "extractive"
        return self._primary.algorithm_name if self._primary else "extractive"

    @property
    def used_fallback(self) -> bool:
        return self._used_fallback

    def is_primary_available(self) -> bool:
        if self._primary_available is not None:
            return self._primary_available

        if self._primary is None:
            self._primary_available = False
            return False

        if hasattr(self._primary, 'is_available'):
            try:
                self._primary_available = self._primary.is_available()
            except Exception:
                self._primary_available = False
        else:
            self._primary_available = True

        return self._primary_available

    def summarize(self, text: str, max_sentences: int = 5) -> str:
        self._used_fallback = False

        if self.is_primary_available():
            try:
                result = self._primary.summarize(text, max_sentences)
                if result and len(result.strip()) > 0:
                    return result
            except Exception as e:
                logger.warning(f"Primary summarizer failed: {e}")
                self._primary_available = False

        if self.enable_fallback and self._fallback:
            logger.info("Falling back to extractive summarizer")
            self._used_fallback = True
            return self._fallback.summarize(text, max_sentences)

        raise RuntimeError("No summarizer available and fallback is disabled")

    def force_extractive(self, text: str, max_sentences: int = 5) -> str:
        self._used_fallback = True
        if self._fallback:
            return self._fallback.summarize(text, max_sentences)
        raise RuntimeError("No fallback summarizer available")
