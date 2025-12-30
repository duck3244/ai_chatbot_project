"""
Main controller integrating chatbot, prediction, and image generation
"""
from typing import Dict, Optional, Union
from models import (
    ChatbotModel,
    SimpleChatbot,
    StockPredictionModel,
    RealEstatePredictionModel,
    DiffusionModel,
    SimpleImageGenerator
)
from utils import IntentClassifier
from PIL import Image


class ChatbotController:
    """
    Main controller that orchestrates different AI models
    based on user intent
    """
    
    def __init__(
        self,
        use_gpu: bool = True,
        load_models_on_init: bool = False
    ):
        """
        Initialize controller
        
        Args:
            use_gpu: Whether to use GPU for models
            load_models_on_init: Whether to load all models immediately
        """
        self.use_gpu = use_gpu
        
        # Initialize intent classifier
        self.intent_classifier = IntentClassifier()
        
        # Initialize models (lazy loading by default)
        if use_gpu:
            self.chatbot = ChatbotModel()
            self.stock_predictor = StockPredictionModel()
            self.real_estate_predictor = RealEstatePredictionModel()
            self.image_generator = DiffusionModel()
        else:
            print("GPU disabled - using simplified models")
            self.chatbot = SimpleChatbot()
            self.stock_predictor = StockPredictionModel()
            self.real_estate_predictor = RealEstatePredictionModel()
            self.image_generator = SimpleImageGenerator()
        
        self.models_loaded = False
        
        if load_models_on_init:
            self.load_all_models()
    
    def load_all_models(self):
        """Preload all models (GPU intensive)"""
        print("Loading all models...")
        
        if self.use_gpu and hasattr(self.chatbot, 'load_model'):
            self.chatbot.load_model()
        
        if self.use_gpu and hasattr(self.image_generator, 'load_model'):
            self.image_generator.load_model()
        
        self.models_loaded = True
        print("All models loaded")
    
    def process_message(self, user_message: str) -> Dict:
        """
        Process user message and route to appropriate model
        
        Args:
            user_message: User's input message
            
        Returns:
            Dictionary containing response and metadata
        """
        print(f"\nProcessing message: '{user_message}'")
        
        # Classify intent
        intent, confidence = self.intent_classifier.classify(user_message)
        print(f"Detected intent: {intent} (confidence: {confidence:.2f})")
        
        # Extract entities
        entities = self.intent_classifier.extract_entities(user_message, intent)
        
        # Route to appropriate handler
        if intent == 'prediction':
            return self._handle_prediction(user_message, entities)
        
        elif intent == 'image_generation':
            return self._handle_image_generation(user_message, entities)
        
        else:
            return self._handle_general_chat(user_message)
    
    def _handle_prediction(self, user_message: str, entities: Dict) -> Dict:
        """
        Handle prediction requests
        
        Args:
            user_message: Original user message
            entities: Extracted entities
            
        Returns:
            Response dictionary with prediction results
        """
        print("Handling prediction request...")
        
        # Generate chatbot acknowledgment
        chatbot_response = self.chatbot.generate_response(
            "사용자가 예측을 요청했습니다. 간단히 응답해주세요: " + user_message
        ) if self.use_gpu else "예측을 진행하겠습니다."
        
        # Determine prediction type
        if any(keyword in user_message for keyword in ['부동산', '아파트', '집']):
            location = entities.get('query', '강남구')
            prediction_result = self.real_estate_predictor.predict_real_estate_price(
                location=location,
                months_ahead=12
            )
            prediction_type = 'real_estate'
        else:
            # Default to stock prediction
            stock_name = entities.get('stock_name', '삼성전자')
            prediction_result = self.stock_predictor.predict_stock_price(
                stock_name=stock_name,
                days_ahead=7
            )
            prediction_type = 'stock'
        
        return {
            'intent': 'prediction',
            'prediction_type': prediction_type,
            'chatbot_response': chatbot_response,
            'prediction_result': prediction_result,
            'response_text': self._format_prediction_text(prediction_result, prediction_type)
        }
    
    def _handle_image_generation(self, user_message: str, entities: Dict) -> Dict:
        """
        Handle image generation requests
        
        Args:
            user_message: Original user message
            entities: Extracted entities
            
        Returns:
            Response dictionary with generated image
        """
        print("Handling image generation request...")
        
        # Generate chatbot acknowledgment
        chatbot_response = self.chatbot.generate_response(
            "사용자가 이미지 생성을 요청했습니다. 간단히 응답해주세요: " + user_message
        ) if self.use_gpu else "이미지를 생성하겠습니다."
        
        # Extract prompt
        prompt = entities.get('prompt', user_message)
        
        # Generate image
        image, filepath = self.image_generator.generate_and_save(
            prompt=prompt,
            num_inference_steps=30 if not self.use_gpu else 50
        )
        
        return {
            'intent': 'image_generation',
            'chatbot_response': chatbot_response,
            'image': image,
            'image_path': filepath,
            'prompt': prompt,
            'response_text': f"이미지를 생성했습니다.\n프롬프트: {prompt}\n저장 위치: {filepath}"
        }
    
    def _handle_general_chat(self, user_message: str) -> Dict:
        """
        Handle general conversation
        
        Args:
            user_message: User's message
            
        Returns:
            Response dictionary with chatbot response
        """
        print("Handling general chat...")
        
        response = self.chatbot.generate_response(user_message)
        
        return {
            'intent': 'general_chat',
            'chatbot_response': response,
            'response_text': response
        }
    
    def _format_prediction_text(self, prediction: Dict, pred_type: str) -> str:
        """
        Format prediction results into readable text
        
        Args:
            prediction: Prediction result dictionary
            pred_type: Type of prediction ('stock' or 'real_estate')
            
        Returns:
            Formatted response text
        """
        if pred_type == 'stock':
            text = f"""
📈 주식 예측 결과 - {prediction.get('stock_name', 'N/A')}

현재 가격: {prediction['current_value']:,.0f}원
예측 가격: {prediction['predicted_value']:,.0f}원
변동률: {prediction['change_percent']:+.2f}% ({prediction['direction']})

신뢰구간:
  - 하한: {prediction['confidence_lower']:,.0f}원
  - 상한: {prediction['confidence_upper']:,.0f}원

예측일: {prediction.get('prediction_date', 'N/A')}
"""
        else:  # real_estate
            text = f"""
🏠 부동산 가격 예측 - {prediction.get('location', 'N/A')}

현재 가격: {prediction['current_value']:,.0f}원
예측 가격: {prediction['predicted_value']:,.0f}원
변동률: {prediction['change_percent']:+.2f}% ({prediction['direction']})

신뢰구간:
  - 하한: {prediction['confidence_lower']:,.0f}원
  - 상한: {prediction['confidence_upper']:,.0f}원

예측 기간: {prediction.get('prediction_period', 'N/A')}
"""
        
        return text.strip()
    
    def clear_conversation(self):
        """Clear chatbot conversation history"""
        if hasattr(self.chatbot, 'clear_history'):
            self.chatbot.clear_history()
        print("Conversation history cleared")


def demo_conversation():
    """
    Demonstrate the chatbot controller with sample conversations
    """
    print("=" * 60)
    print("AI Chatbot Controller Demo")
    print("=" * 60)
    
    # Initialize controller (without GPU for demo)
    controller = ChatbotController(use_gpu=False)
    
    # Sample conversations
    test_messages = [
        "안녕하세요!",
        "삼성전자 주식 다음 주 가격을 예측해주세요",
        "강남구 아파트 가격이 내년에 얼마나 오를까요?",
        "석양이 지는 바닷가에서 산책하는 고양이 그림을 그려주세요",
    ]
    
    for message in test_messages:
        print("\n" + "=" * 60)
        response = controller.process_message(message)
        print(f"\nResponse Type: {response['intent']}")
        print(f"\nResponse:\n{response['response_text']}")
        
        if 'image_path' in response:
            print(f"\nImage saved at: {response['image_path']}")
    
    print("\n" + "=" * 60)
    print("Demo completed")


if __name__ == "__main__":
    # Run demo
    demo_conversation()
