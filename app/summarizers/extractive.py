import re
from collections import Counter
from typing import List, Tuple
import jieba

from app.summarizers.base import BaseSummarizer
from app.summarizers.stopwords import STOP_WORDS


class ExtractiveSummarizer(BaseSummarizer):

    @property
    def algorithm_name(self) -> str:
        return "extractive"

    def summarize(self, text: str, max_sentences: int = 5) -> str:
        cleaned_text = self._clean_markdown(text)

        sentences = self.split_sentences(cleaned_text)

        if len(sentences) <= max_sentences:
            return "".join(sentences)

        word_freq = self._calculate_word_frequency(cleaned_text)

        if not word_freq:
            selected = sentences[:max_sentences]
            return "".join(selected)

        sentence_scores = self._score_sentences(sentences, word_freq)

        top_sentences = sorted(
            sentence_scores,
            key=lambda x: (x[1], -x[0]),
            reverse=True
        )[:max_sentences]

        selected_indices = {idx for idx, _ in top_sentences}

        result = []
        for idx, sent in enumerate(sentences):
            if idx in selected_indices:
                result.append(sent)

        result_text = "".join(result)
        result_sentences = self.split_sentences(result_text)
        if len(result_sentences) > max_sentences:
            result_text = "".join(result_sentences[:max_sentences])

        return result_text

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
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _calculate_word_frequency(self, text: str) -> Counter:
        has_chinese = bool(re.search(r'[\u4e00-\u9fff]', text))
        has_english = bool(re.search(r'[a-zA-Z]{2,}', text))

        if has_chinese and has_english:
            return self._mixed_word_frequency(text)
        elif has_chinese:
            return self._chinese_word_frequency(text)
        elif has_english:
            return self._english_word_frequency(text)
        else:
            return Counter()

    def _chinese_word_frequency(self, text: str) -> Counter:
        words = jieba.cut(text)
        filtered_words = [
            word for word in words
            if word not in STOP_WORDS
            and len(word.strip()) > 1
            and not re.match(r'^\d+$', word)
            and not re.match(r'^[a-zA-Z]$', word)
        ]
        return Counter(filtered_words)

    def _english_word_frequency(self, text: str) -> Counter:
        text_lower = text.lower()
        words = re.findall(r'\b[a-zA-Z]{2,}\b', text_lower)
        english_stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at',
            'to', 'for', 'of', 'with', 'by', 'from', 'is', 'are',
            'was', 'were', 'be', 'been', 'being', 'have', 'has',
            'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'must', 'shall', 'can', 'need',
            'this', 'that', 'these', 'those', 'it', 'its', 'as',
            'if', 'when', 'where', 'what', 'which', 'who', 'whom',
            'whose', 'why', 'how', 'all', 'each', 'every', 'both',
            'few', 'more', 'most', 'other', 'some', 'such', 'no',
            'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
            'very', 'just', 'also', 'now', 'here', 'there', 'then',
            'once', 'again', 'further', 'about', 'against', 'between',
            'into', 'through', 'during', 'before', 'after', 'above',
            'below', 'up', 'down', 'out', 'off', 'over', 'under',
            'again', 'further', 'then', 'once'
        }
        filtered_words = [word for word in words if word not in english_stopwords]
        return Counter(filtered_words)

    def _mixed_word_frequency(self, text: str) -> Counter:
        words = jieba.cut(text)
        english_stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at',
            'to', 'for', 'of', 'with', 'by', 'from', 'is', 'are',
            'was', 'were', 'be', 'been', 'being', 'have', 'has',
            'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'must', 'shall', 'can', 'need'
        }
        filtered_words = []
        for word in words:
            word_lower = word.lower()
            is_english = re.match(r'^[a-zA-Z]+$', word)
            if is_english:
                if len(word) > 1 and word_lower not in english_stopwords:
                    filtered_words.append(word_lower)
            else:
                if (word not in STOP_WORDS
                        and len(word.strip()) > 1
                        and not re.match(r'^\d+$', word)):
                    filtered_words.append(word)
        return Counter(filtered_words)

    def _score_sentences(self, sentences: List[str], word_freq: Counter) -> List[Tuple[int, float]]:
        scores = []
        max_freq = max(word_freq.values()) if word_freq else 1

        for idx, sentence in enumerate(sentences):
            has_chinese = bool(re.search(r'[\u4e00-\u9fff]', sentence))
            has_english = bool(re.search(r'[a-zA-Z]{2,}', sentence))

            if has_chinese:
                words = list(jieba.cut(sentence))
            elif has_english:
                words = re.findall(r'\b[a-zA-Z]{2,}\b', sentence.lower())
            else:
                words = list(jieba.cut(sentence))

            sentence_words = [
                word for word in words
                if len(word.strip()) > 0
            ]

            if not sentence_words:
                scores.append((idx, 0.0))
                continue

            score = 0.0
            for word in sentence_words:
                word_lower = word.lower()
                if word in word_freq:
                    score += word_freq[word] / max_freq
                elif word_lower in word_freq:
                    score += word_freq[word_lower] / max_freq

            normalized_score = score / len(sentence_words) if sentence_words else 0
            scores.append((idx, normalized_score))

        return scores
