"""
Intent Classifier for determining user's intention
"""
import re
from typing import Dict, Tuple
from config import INTENT_KEYWORDS, INTENT_THRESHOLDS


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
            'general_chat': 0,
        }
        
        # Check prediction keywords
        for keyword in self.intent_keywords['prediction']:
            if keyword.lower() in text_lower:
                scores['prediction'] += 1
        
        # Check image generation keywords
        for keyword in self.intent_keywords['image_generation']:
            if keyword.lower() in text_lower:
                scores['image_generation'] += 1
        
        # Normalize scores
        max_score = max(scores.values())
        if max_score == 0:
            return 'general_chat', 1.0
        
        # Find intent with highest score
        best_intent = None
        for intent in ['prediction', 'image_generation']:  # 우선순위 순서
            if scores[intent] == max_score and scores[intent] > 0:
                best_intent = intent
                break
        
        if best_intent:
            # Calculate confidence (더 많은 키워드 매칭 = 더 높은 신뢰도)
            confidence = min(0.7 + (scores[best_intent] * 0.15), 0.95)
            return best_intent, confidence
        
        return 'general_chat', 0.8
    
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
            
            # Common Korean stock names
            stock_patterns = [
                '삼성전자', '현대차', 'SK하이닉스', '네이버', '카카오',
                'LG전자', '포스코', '기아', 'NAVER', 'KAKAO'
            ]
            
            for stock in stock_patterns:
                if stock in text:
                    entities['stock_name'] = stock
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
