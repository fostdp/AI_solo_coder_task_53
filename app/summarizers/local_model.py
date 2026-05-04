import re
from typing import Optional

from app.summarizers.abstractive import AbstractiveSummarizer
from app.config import settings


class LocalModelSummarizer(AbstractiveSummarizer):

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: str = "cpu"
    ):
        self.model_name = model_name or settings.LOCAL_MODEL_NAME or "facebook/bart-large-cnn"
        self.device = device
        self._pipeline = None
        self._available: Optional[bool] = None

    @property
    def algorithm_name(self) -> str:
        return "abstractive_local"

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        
        try:
            self._get_pipeline()
            self._available = True
        except Exception:
            self._available = False
        
        return self._available

    def _get_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        
        try:
            from transformers import pipeline
            self._pipeline = pipeline(
                "summarization",
                model=self.model_name,
                device=self.device
            )
            return self._pipeline
        except ImportError:
            raise RuntimeError(
                "transformers library not installed. "
                "Install it with: pip install transformers torch"
            )

    def summarize(self, text: str, max_sentences: int = 5) -> str:
        if not self.is_available():
            raise RuntimeError("Local summarization model is not available")

        cleaned_text = self._clean_markdown(text)
        
        max_new_tokens = max_sentences * 50
        min_new_tokens = max_sentences * 20
        
        pipe = self._get_pipeline()
        
        result = pipe(
            cleaned_text,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            do_sample=False,
            num_beams=4,
            early_stopping=True,
        )

        if result and len(result) > 0:
            summary = result[0].get("summary_text", "")
            if summary:
                sentences = self.split_sentences(summary)
                if len(sentences) > max_sentences:
                    return "".join(sentences[:max_sentences])
                return summary

        raise RuntimeError("Failed to generate summary with local model")

    def _clean_markdown(self, text: str) -> str:
        text = re.sub(r'#{1,6}\s+', '', text)
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
        text = re.sub(r'\*(.+?)\*', r'\1', text)
        text = re.sub(r'_{1,2}(.+?)_{1,2}', r'\1', text)
        text = re.sub(r'`{1,3}(.+?)`{1,3}', r'\1', text)
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
        text = re.sub(r'!\[([^\]]*)\]\([^)]+\)', '', text)
        text = re.sub(r'^[-*+]\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\d+\.\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'~{1,2}(.+?)~{1,2}', r'\1', text)
        text = re.sub(r'\n{2,}', '\n\n', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
