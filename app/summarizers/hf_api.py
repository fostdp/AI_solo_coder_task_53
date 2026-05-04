import re
from typing import Optional, Dict, Any
import urllib.request
import urllib.error
import json

from app.summarizers.abstractive import AbstractiveSummarizer
from app.config import settings


class HFApiSummarizer(AbstractiveSummarizer):

    def __init__(
        self,
        api_token: Optional[str] = None,
        api_url: Optional[str] = None,
        timeout: int = 30,
        max_retries: int = 2
    ):
        self.api_token = api_token or settings.HF_API_TOKEN
        self.api_url = api_url or settings.HF_API_URL
        self.timeout = timeout or settings.HF_TIMEOUT
        self.max_retries = max_retries or settings.HF_MAX_RETRIES
        self._available: Optional[bool] = None

    @property
    def algorithm_name(self) -> str:
        return "abstractive_hf_api"

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        
        if not self.api_url:
            self._available = False
            return False
        
        try:
            test_text = "Hello world."
            result = self._query_api({"inputs": test_text, "parameters": {"max_length": 10}})
            self._available = result is not None
        except Exception:
            self._available = False
        
        return self._available

    def summarize(self, text: str, max_sentences: int = 5) -> str:
        if not self.is_available():
            raise RuntimeError("Hugging Face API is not available")

        cleaned_text = self._clean_markdown(text)
        
        max_new_tokens = max_sentences * 50
        min_new_tokens = max_sentences * 20
        
        parameters = {
            "max_new_tokens": max_new_tokens,
            "min_new_tokens": min_new_tokens,
            "do_sample": False,
            "num_beams": 4,
            "early_stopping": True,
        }

        payload = {
            "inputs": cleaned_text,
            "parameters": parameters
        }

        last_error = None
        for attempt in range(self.max_retries):
            try:
                result = self._query_api(payload)
                if result and isinstance(result, list) and len(result) > 0:
                    summary = result[0].get("summary_text", "")
                    if summary:
                        sentences = self.split_sentences(summary)
                        if len(sentences) > max_sentences:
                            return "".join(sentences[:max_sentences])
                        return summary
            except Exception as e:
                last_error = e
                continue
        
        raise RuntimeError(f"Hugging Face API failed after {self.max_retries} attempts: {last_error}")

    def _query_api(self, payload: Dict[str, Any]) -> Optional[Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"

        data = json.dumps(payload).encode("utf-8")
        
        req = urllib.request.Request(
            self.api_url,
            data=data,
            headers=headers,
            method="POST"
        )
        
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                error_body = e.read().decode("utf-8")
                error_data = json.loads(error_body)
                if "error" in error_data:
                    return None
            except Exception:
                pass
            return None
        except Exception:
            return None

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
