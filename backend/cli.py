"""
Command-line interface for the AI chatbot
"""
import argparse
import os
from main import ChatbotController
from PIL import Image


def _can_show_image() -> bool:
    """True only when an interactive display is likely available."""
    if os.name == 'nt' or os.uname().sysname == 'Darwin':
        return True
    return bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))


class ChatbotCLI:
    """Command-line interface for chatbot"""

    def __init__(self, use_gpu: bool = True):
        """
        Initialize CLI
        
        Args:
            use_gpu: Whether to use GPU for models
        """
        self.controller = ChatbotController(use_gpu=use_gpu)
        self.running = True
    
    def display_welcome(self):
        """Display welcome message"""
        print("\n" + "=" * 70)
        print(" " * 20 + "AI Chatbot System")
        print("=" * 70)
        print("\n기능:")
        print("  1. 일반 대화")
        print("  2. 주식/부동산 가격 예측")
        print("  3. AI 이미지 생성")
        print("\n명령어:")
        print("  - 'quit' 또는 'exit': 종료")
        print("  - 'clear': 대화 기록 삭제")
        print("  - 'help': 도움말")
        print("=" * 70 + "\n")
    
    def display_help(self):
        """Display help message"""
        help_text = """
사용 예시:

1. 일반 대화:
   "안녕하세요"
   "날씨가 좋네요"

2. 가격 예측:
   "삼성전자 주식 다음 주 가격 예측해줘"
   "강남구 아파트 가격 전망을 알려줘"
   "현대차 주가가 얼마나 오를까?"

3. 이미지 생성:
   "석양이 지는 바다 그림 그려줘"
   "산속의 오두막 이미지를 만들어줘"
   "고양이가 노는 공원 사진을 생성해줘"

명령어:
  - quit, exit: 프로그램 종료
  - clear: 대화 기록 삭제
  - help: 이 도움말 표시
"""
        print(help_text)
    
    def display_response(self, response: dict):
        """
        Display response in formatted way
        
        Args:
            response: Response dictionary from controller
        """
        print("\n" + "-" * 70)
        
        intent = response.get('intent')
        
        if intent == 'prediction':
            print("📊 예측 결과:")
            print(response['response_text'])
        
        elif intent == 'image_generation':
            print("🎨 이미지 생성 완료:")
            print(f"\n프롬프트: {response.get('prompt', 'N/A')}")
            print(f"저장 위치: {response.get('image_path', 'N/A')}")
            
            # Optionally display image if a GUI is available
            if response.get('image') and _can_show_image():
                try:
                    response['image'].show()
                except Exception as e:
                    print(f"(이미지 미리보기 실패: {e})")
        
        else:  # general_chat
            print("💬 챗봇:")
            print(response['response_text'])
        
        print("-" * 70 + "\n")
    
    def run(self):
        """Run the CLI interface"""
        self.display_welcome()
        
        while self.running:
            try:
                # Get user input
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.lower() in ['quit', 'exit', '종료']:
                    print("\n프로그램을 종료합니다. 안녕히 가세요!")
                    self.running = False
                    break
                
                elif user_input.lower() in ['clear', '삭제']:
                    self.controller.clear_conversation()
                    print("\n대화 기록이 삭제되었습니다.\n")
                    continue
                
                elif user_input.lower() in ['help', '도움말']:
                    self.display_help()
                    continue
                
                # Process message
                response = self.controller.process_message(user_input)
                
                # Display response
                self.display_response(response)
            
            except KeyboardInterrupt:
                print("\n\n프로그램을 종료합니다. 안녕히 가세요!")
                self.running = False
                break
            
            except Exception as e:
                print(f"\n오류가 발생했습니다: {str(e)}\n")


def main():
    """Main entry point for CLI"""
    parser = argparse.ArgumentParser(
        description='AI Chatbot with prediction and image generation'
    )
    
    parser.add_argument(
        '--cpu',
        action='store_true',
        help='Force CPU-only mode (use rule-based stubs)'
    )

    parser.add_argument(
        '--demo',
        action='store_true',
        help='Run demo conversation instead of interactive mode'
    )

    args = parser.parse_args()

    if args.demo:
        # Run demo from main.py
        from main import demo_conversation
        demo_conversation()
    else:
        # Run interactive CLI (GPU by default)
        cli = ChatbotCLI(use_gpu=not args.cpu)
        cli.run()


if __name__ == "__main__":
    main()
