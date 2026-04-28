"""
Intent Classifier for determining user's intention
"""
import re
from typing import Dict, Tuple
from config import INTENT_KEYWORDS, INTENT_THRESHOLDS


# 사용자 입력에 등장할 수 있는 종목 표기 → 표준 표시명. 길이가 긴 alias가
# 짧은 alias의 부분문자열이 되는 경우(예: '현대' ⊂ '현대자동차')를 막기 위해
# 매칭 시 길이 내림차순으로 검사한다.
STOCK_ALIASES: Dict[str, str] = {
    '삼성전자': '삼성전자',
    '삼성': '삼성전자',
    '현대자동차': '현대자동차',
    '현대차': '현대자동차',
    '현대': '현대자동차',
    'SK하이닉스': 'SK하이닉스',
    '하이닉스': 'SK하이닉스',
    '네이버': '네이버',
    'NAVER': '네이버',
    '카카오': '카카오',
    'KAKAO': '카카오',
    'LG전자': 'LG전자',
    'LG': 'LG전자',
    '포스코': '포스코',
    'POSCO': '포스코',
    '기아차': '기아',
    '기아': '기아',
}
_STOCK_ALIASES_BY_LEN = sorted(STOCK_ALIASES.keys(), key=len, reverse=True)


class IntentClassifier:
    """
    Simple keyword-based intent classifier
    For production, consider using transformer-based models
    """
    
    def __init__(self):
        self.intent_keywords = INTENT_KEYWORDS
        self.thresholds = INTENT_THRESHOLDS
    
    def classify(self, text: str) -> Tuple[str, float]:
        """
        Classify user intent based on keywords

        Args:
            text: User input text

        Returns:
            Tuple of (intent, confidence_score)
        """
        text_lower = text.lower()

        # Count keyword matches for each intent
        scores = {
            'prediction': 0,
            'image_generation': 0,
        }
        for intent_name in scores:
            for keyword in self.intent_keywords.get(intent_name, []):
                if keyword.lower() in text_lower:
                    scores[intent_name] += 1

        max_score = max(scores.values())
        if max_score == 0:
            return 'general_chat', 1.0

        # Pick winner (prediction wins on ties — checked first)
        best_intent = next(
            (i for i in ('prediction', 'image_generation') if scores[i] == max_score),
            None,
        )
        if best_intent is None:
            return 'general_chat', 0.8

        # Confidence = match ratio against that intent's keyword set, capped at 0.95.
        # Compared against INTENT_THRESHOLDS in caller code.
        keyword_count = max(1, len(self.intent_keywords.get(best_intent, [])))
        confidence = min(scores[best_intent] / keyword_count * 4, 0.95)
        # Floor so a single strong keyword still crosses the 0.5 chat threshold.
        confidence = max(confidence, 0.55)
        return best_intent, confidence
    
    def extract_entities(self, text: str, intent: str) -> Dict:
        """
        Extract relevant entities based on intent
        
        Args:
            text: User input text
            intent: Classified intent
            
        Returns:
            Dictionary of extracted entities
        """
        entities = {}
        
        if intent == 'prediction':
            # Extract stock symbols or keywords
            entities['query'] = text

            for alias in _STOCK_ALIASES_BY_LEN:
                if alias in text:
                    entities['stock_name'] = STOCK_ALIASES[alias]
                    break
        
        elif intent == 'image_generation':
            # Extract image description
            # Remove command words and keep description
            prompt_text = text
            for keyword in ['그림', '이미지', '그려줘', '만들어줘', '생성해줘']:
                prompt_text = prompt_text.replace(keyword, '')
            
            entities['prompt'] = prompt_text.strip()
        
        return entities


class TransformerIntentClassifier(IntentClassifier):
    """
    Advanced intent classifier using transformer models
    Can be implemented with sentence-transformers
    """
    
    def __init__(self):
        super().__init__()
        # Placeholder for transformer model
        # from sentence_transformers import SentenceTransformer
        # self.model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-mpnet-base-v2')
        pass
    
    def classify(self, text: str) -> Tuple[str, float]:
        """
        Use semantic similarity for intent classification
        This is a placeholder for actual implementation
        """
        # For now, fallback to keyword-based
        return super().classify(text)
