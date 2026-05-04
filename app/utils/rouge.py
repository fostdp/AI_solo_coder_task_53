import re
from typing import Dict, List, Tuple, Any
from collections import Counter


class RougeScorer:

    def __init__(self, use_stemmer: bool = False, language: str = "chinese"):
        self.use_stemmer = use_stemmer
        self.language = language

    def _tokenize(self, text: str) -> List[str]:
        if self.language == "chinese":
            return self._tokenize_chinese(text)
        else:
            return self._tokenize_english(text)

    def _tokenize_chinese(self, text: str) -> List[str]:
        try:
            import jieba
            tokens = list(jieba.cut(text))
            tokens = [t.strip() for t in tokens if t.strip()]
            return tokens
        except ImportError:
            chars = [c for c in text if c.strip()]
            return chars

    def _tokenize_english(self, text: str) -> List[str]:
        text = text.lower()
        tokens = re.findall(r'\b\w+\b', text)
        return tokens

    def _get_ngrams(self, tokens: List[str], n: int = 1) -> Counter:
        ngrams = Counter()
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i + n])
            ngrams[ngram] += 1
        return ngrams

    def _lcs(self, a: List[str], b: List[str]) -> int:
        m, n = len(a), len(b)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if a[i - 1] == b[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        
        return dp[m][n]

    def rouge_1(self, candidate: str, reference: str) -> Dict[str, float]:
        cand_tokens = self._tokenize(candidate)
        ref_tokens = self._tokenize(reference)

        cand_ngrams = self._get_ngrams(cand_tokens, 1)
        ref_ngrams = self._get_ngrams(ref_tokens, 1)

        overlap = 0
        for ngram, count in ref_ngrams.items():
            if ngram in cand_ngrams:
                overlap += min(count, cand_ngrams[ngram])

        ref_count = len(ref_tokens)
        cand_count = len(cand_tokens)

        if ref_count == 0 or cand_count == 0:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        precision = overlap / cand_count
        recall = overlap / ref_count
        
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)
        }

    def rouge_l(self, candidate: str, reference: str) -> Dict[str, float]:
        cand_tokens = self._tokenize(candidate)
        ref_tokens = self._tokenize(reference)

        ref_count = len(ref_tokens)
        cand_count = len(cand_tokens)

        if ref_count == 0 or cand_count == 0:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        lcs_length = self._lcs(cand_tokens, ref_tokens)

        precision = lcs_length / cand_count
        recall = lcs_length / ref_count

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)
        }

    def score(self, candidate: str, reference: str) -> Dict[str, Any]:
        return {
            "rouge-1": self.rouge_1(candidate, reference),
            "rouge-l": self.rouge_l(candidate, reference)
        }

    def score_multi_ref(
        self, 
        candidate: str, 
        references: List[str]
    ) -> Dict[str, Any]:
        if not references:
            return {
                "rouge-1": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
                "rouge-l": {"precision": 0.0, "recall": 0.0, "f1": 0.0}
            }

        all_scores = [self.score(candidate, ref) for ref in references]

        max_rouge_1 = max(all_scores, key=lambda x: x["rouge-1"]["f1"])["rouge-1"]
        max_rouge_l = max(all_scores, key=lambda x: x["rouge-l"]["f1"])["rouge-l"]

        return {
            "rouge-1": max_rouge_1,
            "rouge-l": max_rouge_l,
            "num_references": len(references)
        }


def calculate_rouge(
    candidate: str, 
    reference: str,
    language: str = "chinese"
) -> Dict[str, Any]:
    scorer = RougeScorer(language=language)
    return scorer.score(candidate, reference)


def calculate_rouge_multi_ref(
    candidate: str, 
    references: List[str],
    language: str = "chinese"
) -> Dict[str, Any]:
    scorer = RougeScorer(language=language)
    return scorer.score_multi_ref(candidate, references)
