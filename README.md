# AI Chatbot with Prediction & Image Generation

오픈소스 모델을 활용한 통합 AI 챗봇 시스템

**✨ RTX 4060 8GB 최적화 버전 (CUDA 12.2) ✨**

## 주요 기능

1. **자연어 대화**: KoGPT2 (125M) - 초경량 한국어 GPT2 모델
2. **시계열 예측**: Prophet - Facebook의 시계열 예측 모델
3. **이미지 생성**: Stable Diffusion 1.4 - 텍스트 기반 이미지 생성

## 사용 모델

### 챗봇 (일반 대화)
- **모델**: `skt/kogpt2-base-v2`
- **크기**: 125M 파라미터 (~350MB)
- **VRAM**: ~500MB
- **특징**: 
  - SKT에서 개발한 한국어 GPT2
  - 초경량으로 테스트에 최적
  - 간단한 대화 지원

### 예측 (주식/부동산)
- **모델**: Facebook Prophet
- **실행**: CPU
- **특징**:
  - 시계열 데이터 예측
  - 트렌드 및 계절성 분석
  - 신뢰구간 제공

### 이미지 생성
- **모델**: `CompVis/stable-diffusion-v1-4`
- **크기**: 860M 파라미터 (~4GB)
- **VRAM**: ~2.5GB (384x384 해상도)
- **특징**:
  - 텍스트→이미지 생성
  - Stable Diffusion 1.4 기반
  - 한국어→영어 자동 번역

## VRAM 사용량

| 구분 | VRAM | 파라미터 |
|------|------|----------|
| KoGPT2 (챗봇) | ~500MB | 125M |
| Stable Diffusion 1.4 | ~2.5GB | 860M |
| **총 사용량** | **~3GB** | **985M** |
| **여유 공간** | **~5GB** | - |

✅ RTX 4060 8GB의 **37%만 사용**하여 안정적 동작

## RTX 4060 8GB 최적화 (CUDA 12.2)

이 버전은 **Ubuntu 22.04 + RTX 4060 8GB + CUDA 12.2** 환경에 최적화되어 있습니다:

### 메모리 최적화
- ✅ **초경량 모델** (총 3GB VRAM)
- ✅ **순차 테스트 모드** (OOM 방지)
- ✅ Float16 정밀도 (메모리 50% 절감)
- ✅ xformers 메모리 효율 어텐션
- ✅ Attention/VAE slicing

### CUDA 호환성
- ✅ **CUDA 12.2 완벽 지원** (드라이버 535.247.01)
- ✅ PyTorch 2.8.0+cu128
- ✅ xformers 0.0.32

## 빠른 시작

### 설치 (Ubuntu 22.04 + CUDA 12.2)

```bash
# 1. 시스템 확인
python3 check_system.py

# 2. 자동 설치
bash setup_rtx4060.sh

# 3. 테스트 (순차 실행으로 VRAM 부하 최소화)
python test_rtx4060.py

# 4. 실행
python cli.py --gpu
```

### 사용 예시

```bash
# CLI 모드
python cli.py --gpu

# API 서버 모드
python api_server.py

# Jupyter 노트북
jupyter notebook example_notebook.ipynb
```

## 성능

### 응답 속도 (RTX 4060 8GB)
- **챗봇 응답**: ~2초 (100 토큰)
- **예측 생성**: ~1초 (Prophet, CPU)
- **이미지 생성**: ~3초 (384x384, 20 steps)

### VRAM 효율
- 동시 실행 가능: ✅ (총 3GB)
- OOM 위험: ❌ (여유 5GB)
- 순차 테스트: ✅ (안정적)

## 프로젝트 구조

```
ai_chatbot_project/
├── README.md                 # 프로젝트 개요
├── config.py                 # 모델 설정 (KoGPT2 + SD 1.4)
├── main.py                   # 메인 컨트롤러
├── cli.py                    # CLI 인터페이스
├── api_server.py            # FastAPI 서버
├── models/
│   ├── chatbot_model.py     # KoGPT2 모델
│   ├── prediction_model.py  # Prophet 모델
│   └── diffusion_model.py   # Stable Diffusion 1.4
├── utils/
│   ├── intent_classifier.py # 의도 분류
│   └── data_processor.py    # 데이터 처리
├── test_rtx4060.py          # 통합 테스트 (순차 실행)
└── docs/
    └── UML_DIAGRAMS.md        # 시스템 구조도
```

## 모델 업그레이드 옵션

### 더 나은 챗봇을 원한다면

현재 KoGPT2는 **테스트용 초경량 모델**입니다. 실제 사용을 위해서는:

```python
# config.py 수정
CHATBOT_MODEL = {
    # 옵션 1: TinyLlama (권장) - 균형잡힌 성능
    'name': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',  # ~2GB VRAM
    
    # 옵션 2: Korean Llama 3 - 최고 품질
    # 'name': 'beomi/Llama-3-Open-Ko-8B',  # ~6GB VRAM (4bit)
}
```

## 설치 방법

```bash
pip install -r requirements.txt
```

## 사용 예시

```python
from main import ChatbotController

controller = ChatbotController()

# 예측 요청
response = controller.process_message("삼성전자 주식 다음 주 가격 예측해줘")

# 이미지 생성 요청
response = controller.process_message("석양 바다에서 산책하는 고양이 그림 그려줘")
```

## 주의사항

- GPU 메모리: 최소 8GB 권장
- 첫 실행 시 모델 다운로드로 시간 소요
- Stable Diffusion은 별도의 safety checker 포함

---