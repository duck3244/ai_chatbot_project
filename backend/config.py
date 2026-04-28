"""
Configuration file for AI Chatbot Project
Optimized for RTX 4060 8GB on Ubuntu 22.04
Lightweight models for testing (Minimal VRAM usage)
"""

# Model configurations - LIGHTWEIGHT FOR TESTING
CHATBOT_MODEL = {
    'name': 'skt/kogpt2-base-v2',  # 초경량 한국어 모델 (~350MB, VRAM ~500MB)
    'device': 'cuda',
    'max_length': 256,  # 512 -> 256 (메모리 절약)
    'temperature': 0.7,
    'top_p': 0.9,
    'load_in_8bit': False,
    'load_in_4bit': False,
    'torch_dtype': 'float16',  # 메모리 절약
}

DIFFUSION_MODEL = {
    'name': 'CompVis/stable-diffusion-v1-4',  # SD 1.4 (~4GB, VRAM ~2.5GB)
    # 더 가벼운 대안: 'runwayml/stable-diffusion-v1-5' (~4GB)
    'device': 'cuda',
    'num_inference_steps': 20,  # 30->20으로 감소 (속도/메모리 향상)
    'guidance_scale': 7.5,
    'image_size': (384, 384),  # 512->384 (메모리 절약)
    'enable_attention_slicing': True,  # 메모리 최적화
    'enable_vae_slicing': True,  # 메모리 최적화
    'enable_xformers': True,  # xformers 사용 (성능 향상)
}

PREDICTION_MODEL = {
    'prophet_params': {
        # Prophet 1.1.5와 호환되는 최소 설정
        'daily_seasonality': True,
        'weekly_seasonality': True,
    },
    'forecast_periods': 7,  # 7 days ahead
}

# Intent classification thresholds
INTENT_THRESHOLDS = {
    'prediction': 0.7,
    'image_generation': 0.7,
    'general_chat': 0.5,
}

# Intent keywords
INTENT_KEYWORDS = {
    'prediction': [
        '예측', '가격', '주식', '시세', '전망', '얼마', '주가',
        '삼성', '애플', '구글', '테슬라', '부동산', '집값',
        'predict', 'price', 'forecast', 'stock', 'real estate'
    ],
    'image_generation': [
        '그림', '이미지', '그려', '생성', '만들어', '사진',
        'image', 'draw', 'generate', 'create', 'picture', 'photo'
    ],
}

# Data paths
DATA_PATHS = {
    'stock_data': './data/sample_stock_data.csv',
    'model_cache': './models/cache/',
    'generated_images': './outputs/images/',
}

# API settings (optional)
API_CONFIG = {
    'host': '0.0.0.0',
    'port': 8000,
    'reload': False,
}
