from typing import Dict, Type, Optional
from app.summarizers.base import BaseSummarizer
from app.summarizers.extractive import ExtractiveSummarizer
from app.summarizers.fallback import FallbackSummarizer
from app.summarizers.hf_api import HFApiSummarizer
from app.summarizers.local_model import LocalModelSummarizer
from app.config import settings


class SummarizerFactory:
    _summarizers: Dict[str, Type[BaseSummarizer]] = {
        "extractive": ExtractiveSummarizer,
        "hf_api": HFApiSummarizer,
        "local": LocalModelSummarizer,
    }

    @classmethod
    def register(cls, name: str, summarizer_class: Type[BaseSummarizer]) -> None:
        cls._summarizers[name] = summarizer_class

    @classmethod
    def create(cls, name: str) -> BaseSummarizer:
        if name not in cls._summarizers:
            raise ValueError(f"Unknown summarizer type: {name}. "
                             f"Available types: {list(cls._summarizers.keys())}")
        return cls._summarizers[name]()


def get_summarizer(summarizer_type: Optional[str] = None) -> BaseSummarizer:
    if summarizer_type is None:
        summarizer_type = settings.SUMMARIZER_TYPE

    if summarizer_type == "auto":
        return FallbackSummarizer()
    elif summarizer_type == "fallback":
        return FallbackSummarizer()

    primary = SummarizerFactory.create(summarizer_type)
    
    if settings.SUMMARIZER_FALLBACK_ENABLED:
        return FallbackSummarizer(primary_summarizer=primary)
    
    return primary
