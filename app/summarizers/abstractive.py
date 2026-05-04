from abc import abstractmethod
from typing import Optional
from app.summarizers.base import BaseSummarizer


class AbstractiveSummarizer(BaseSummarizer):

    @property
    def algorithm_name(self) -> str:
        return "abstractive"

    @abstractmethod
    def summarize(self, text: str, max_sentences: int = 5) -> str:
        pass

    @abstractmethod
    def is_available(self) -> bool:
        pass
