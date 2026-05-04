from abc import ABC, abstractmethod
from typing import List


class BaseSummarizer(ABC):

    @abstractmethod
    def summarize(self, text: str, max_sentences: int = 5) -> str:
        pass

    @property
    @abstractmethod
    def algorithm_name(self) -> str:
        pass

    def split_sentences(self, text: str) -> List[str]:
        import re
        text = text.replace("\n", " ").replace("\r", " ")
        text = re.sub(r'\s+', ' ', text)
        
        has_chinese = bool(re.search(r'[\u4e00-\u9fff]', text))
        has_english = bool(re.search(r'[a-zA-Z]', text))
        
        if has_chinese and has_english:
            return self._split_mixed_sentences(text)
        elif has_chinese:
            return self._split_chinese_sentences(text)
        elif has_english:
            return self._split_english_sentences(text)
        else:
            return self._split_chinese_sentences(text)
    
    def _split_chinese_sentences(self, text: str) -> List[str]:
        import re
        sentences = re.split(r'([。！？；])', text)
        result = []
        for i in range(0, len(sentences) - 1, 2):
            if sentences[i].strip():
                result.append(sentences[i].strip() + sentences[i + 1])
        if len(sentences) % 2 == 1 and sentences[-1].strip():
            result.append(sentences[-1].strip())
        return result
    
    def _split_english_sentences(self, text: str) -> List[str]:
        import re
        text = re.sub(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s', '|SPLIT|', text)
        sentences = text.split('|SPLIT|')
        result = []
        for s in sentences:
            s = s.strip()
            if s:
                if not re.search(r'[\.\?\!]$', s):
                    s += '.'
                result.append(s)
        return result
    
    def _split_mixed_sentences(self, text: str) -> List[str]:
        import re
        temp_markers = []
        
        def preserve_abbreviation(match):
            temp_markers.append(match.group(0))
            return f'|ABBR_{len(temp_markers)-1}|'
        
        text = re.sub(r'(?<![A-Z])[A-Z]\.(?:\s*[A-Z]\.)*', preserve_abbreviation, text)
        text = re.sub(r'(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|Inc|Ltd|Co|Corp)\.', preserve_abbreviation, text, flags=re.IGNORECASE)
        text = re.sub(r'(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.', preserve_abbreviation, text, flags=re.IGNORECASE)
        text = re.sub(r'(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\.', preserve_abbreviation, text, flags=re.IGNORECASE)
        text = re.sub(r'(?:etc|vs|i\.e|e\.g)\.', preserve_abbreviation, text, flags=re.IGNORECASE)
        
        chinese_end = r'([。！？；])'
        english_end = r'(?<![A-Z0-9])([\.\?\!])(?=\s+[A-Z]|\s*$|\s*[\u4e00-\u9fff])'
        
        def add_split(match):
            return match.group(0) + '|SPLIT|'
        
        text = re.sub(chinese_end, add_split, text)
        text = re.sub(english_end, add_split, text)
        
        sentences = text.split('|SPLIT|')
        result = []
        
        for s in sentences:
            for i, marker in enumerate(temp_markers):
                s = s.replace(f'|ABBR_{i}|', marker)
            
            s = s.strip()
            if s:
                result.append(s)
        
        return result
