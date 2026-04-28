"""
Chatbot model — KoGPT2 (skt/kogpt2-base-v2) by default.
Supports Llama-style instruction models via the same class.
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Optional
from config import CHATBOT_MODEL


class ChatbotModel:
    """
    Conversational chatbot. Default model is KoGPT2; Llama-style models also supported.
    """
    
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize chatbot model
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to run model on ('cuda' or 'cpu')
        """
        self.model_name = model_name or CHATBOT_MODEL['name']
        self.device = device or CHATBOT_MODEL['device']
        
        # Check CUDA availability
        if self.device == 'cuda' and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.device = 'cpu'
        
        self.tokenizer = None
        self.model = None
        self.conversation_history = []
        
    def load_model(self):
        """Load the GPT2 model and tokenizer with RTX 4060 optimizations"""
        print(f"Loading chatbot model: {self.model_name}")
        print("Applying RTX 4060 8GB optimizations...")
        
        # Check if model is GPT2-based (kogpt2)
        is_gpt2 = 'gpt2' in self.model_name.lower() or 'kogpt' in self.model_name.lower()
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # RTX 4060 최적화 설정
        # transformers <4.56은 torch_dtype만 인식. 4.56+는 둘 다 받음 → torch_dtype로 통일.
        model_kwargs = {
            'torch_dtype': torch.float16,
            'low_cpu_mem_usage': True,
        }
        
        # GPT2 모델은 device_map 지원 안함
        if not is_gpt2:
            model_kwargs['device_map'] = 'auto'  # 자동 GPU 할당
        
        # 4bit 양자화 옵션 (필요시)
        if CHATBOT_MODEL.get('load_in_4bit', False):
            from transformers import BitsAndBytesConfig
            model_kwargs['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            print("✓ 4-bit quantization enabled (max memory saving)")
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs
        )
        
        # GPT2 모델은 수동으로 GPU로 이동
        if is_gpt2 and self.device == 'cuda':
            self.model = self.model.to(self.device)
            print(f"✓ Model moved to {self.device}")
        
        # Set padding token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # CUDA optimizations
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.cuda.empty_cache()
            print("✓ CUDA optimizations applied")
        
        print("Chatbot model loaded successfully")
        self._print_memory_usage()
    
    def _print_memory_usage(self):
        """Print current GPU memory usage"""
        if torch.cuda.is_available():
            try:
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
                total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                print(f"GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved, {total:.2f}GB total")
            except Exception as e:
                print(f"Could not get GPU memory info: {e}")
    
    def generate_response(
        self,
        user_message: str,
        max_length: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """
        Generate response to user message
        
        Args:
            user_message: User's input message
            max_length: Maximum length of generated response
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            
        Returns:
            Generated response text
        """
        if self.model is None:
            self.load_model()
        
        # Add user message to conversation history
        self.conversation_history.append({
            'role': 'user',
            'content': user_message
        })
        
        # Format conversation for Llama
        formatted_prompt = self._format_conversation()
        
        # Tokenize
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=max_length
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            # Check if GPT2 model
            is_gpt2 = 'gpt2' in self.model_name.lower() or 'kogpt' in self.model_name.lower()
            
            if is_gpt2:
                # GPT2 settings - shorter, less repetitive
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=100,  # Shorter responses for GPT2
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.5,  # Prevent repetition
                    no_repeat_ngram_size=3,  # Prevent repeating 3-grams
                )
            else:
                # Llama settings
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
        
        # Decode response
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the new response
        response = self._extract_assistant_response(full_response, formatted_prompt)
        
        # Add to conversation history
        self.conversation_history.append({
            'role': 'assistant',
            'content': response
        })
        
        return response
    
    def _format_conversation(self) -> str:
        """
        Format conversation history for generation
        Supports both GPT2 (KoGPT2) and Llama formats
        
        Returns:
            Formatted conversation string
        """
        # Check if using GPT2-based model (KoGPT2)
        is_gpt2 = 'gpt2' in self.model_name.lower() or 'kogpt' in self.model_name.lower()
        
        if is_gpt2:
            # Simple format for GPT2 models
            # Only use the last user message to avoid confusion
            if self.conversation_history:
                last_message = self.conversation_history[-1]
                if last_message['role'] == 'user':
                    # Simple prompt format for KoGPT2
                    return f"사용자: {last_message['content']}\n챗봇:"
            return "챗봇:"
        else:
            # Llama format for instruction-tuned models
            formatted = "<|begin_of_text|>"
            
            for message in self.conversation_history:
                if message['role'] == 'user':
                    formatted += f"<|start_header_id|>user<|end_header_id|>\n\n{message['content']}<|eot_id|>"
                elif message['role'] == 'assistant':
                    formatted += f"<|start_header_id|>assistant<|end_header_id|>\n\n{message['content']}<|eot_id|>"
            
            # Add assistant header for response
            formatted += "<|start_header_id|>assistant<|end_header_id|>\n\n"
            
            return formatted
    
    def _extract_assistant_response(self, full_response: str, prompt: str) -> str:
        """
        Extract only the assistant's response from full generation
        
        Args:
            full_response: Full generated text
            prompt: Original prompt
            
        Returns:
            Extracted response
        """
        # Check if GPT2 model
        is_gpt2 = 'gpt2' in self.model_name.lower() or 'kogpt' in self.model_name.lower()
        
        if is_gpt2:
            # For GPT2, extract after "챗봇:"
            if "챗봇:" in full_response:
                response = full_response.split("챗봇:")[-1]
            else:
                response = full_response
            
            # Remove prompt if present
            if prompt in response:
                response = response.replace(prompt, '')
            
            # Clean up
            response = response.strip()
            
            # Remove any remaining "사용자:" parts
            if "사용자:" in response:
                response = response.split("사용자:")[0]
            
            # Limit length and clean up repetitions
            lines = response.split('\n')
            clean_lines = []
            for line in lines[:10]:  # Max 10 lines
                line = line.strip()
                if line and not line.startswith('#'):  # Remove hashtag spam
                    clean_lines.append(line)
                    if len(clean_lines) >= 3:  # Max 3 meaningful lines
                        break
            
            response = ' '.join(clean_lines)
            
        else:
            # Llama format
            # Remove the prompt part
            if prompt in full_response:
                response = full_response.split(prompt)[-1]
            else:
                response = full_response
            
            # Clean up special tokens
            response = response.replace('<|eot_id|>', '')
            response = response.replace('<|end_of_text|>', '')
            response = response.strip()
        
        return response if response else "죄송합니다. 응답을 생성할 수 없습니다."
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
    
    def get_conversation_history(self) -> List[Dict]:
        """
        Get conversation history
        
        Returns:
            List of conversation messages
        """
        return self.conversation_history.copy()


class SimpleChatbot:
    """
    Simplified chatbot for systems without GPU
    Uses rule-based responses
    """
    
    def __init__(self):
        self.conversation_history = []
    
    def generate_response(self, user_message: str) -> str:
        """
        Generate simple rule-based response
        
        Args:
            user_message: User's input
            
        Returns:
            Response text
        """
        self.conversation_history.append({
            'role': 'user',
            'content': user_message
        })
        
        # Simple response logic
        response = "알겠습니다. 요청하신 작업을 처리하겠습니다."
        
        self.conversation_history.append({
            'role': 'assistant',
            'content': response
        })
        
        return response
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
