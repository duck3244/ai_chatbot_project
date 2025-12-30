# RTX 4060 8GB 설치 체크리스트

## 📋 설치 전 준비사항

### 하드웨어
- [ ] RTX 4060 8GB GPU 장착 확인
- [ ] 16GB 이상 RAM 확인
- [ ] 20GB 이상 저장공간 확인

### 소프트웨어
- [ ] Ubuntu 22.04 LTS 설치됨
- [ ] 인터넷 연결 확인

---

## 🔧 설치 단계

### 1단계: NVIDIA 드라이버
```bash
# GPU 확인
nvidia-smi

# 드라이버 버전 535 이상 확인
# CUDA Version 12.x 확인
```
- [ ] nvidia-smi 정상 작동
- [ ] RTX 4060 감지됨
- [ ] CUDA 12.x 표시됨

### 2단계: Python 환경
```bash
python3 --version  # 3.10 이상
```
- [ ] Python 3.10+ 설치됨

### 3단계: 설치 검증
```bash
source venv/bin/activate
python test_rtx4060.py
```
- [ ] CUDA 테스트 통과
- [ ] xformers 테스트 통과
- [ ] 모델 로딩 테스트 통과

---

## ✅ 기능 테스트

### 챗봇 테스트
```bash
python cli.py --gpu
```
입력: "안녕하세요"
- [ ] 응답 정상 생성됨
- [ ] GPU 메모리 ~2GB 사용

### 예측 테스트
입력: "삼성전자 주가 예측해줘"
- [ ] 예측 결과 출력됨
- [ ] 신뢰구간 표시됨

### 이미지 생성 테스트
입력: "고양이 그림 그려줘"
- [ ] 이미지 생성 완료 (~8초)
- [ ] 이미지 파일 저장됨
- [ ] GPU 메모리 ~3.5GB 사용

---

## 📊 성능 확인

### GPU 메모리 사용량
```bash
nvidia-smi
```
- [ ] 챗봇: ~2GB
- [ ] 이미지 생성: ~3.5GB
- [ ] 전체: ~5.5GB 이하 (8GB 안전)

### 응답 시간
- [ ] 챗봇 응답: 2-3초
- [ ] 이미지 생성: 8-10초
- [ ] 예측: 1초 이내

---

## 🔍 문제 해결 체크

### CUDA 문제
- [ ] `nvidia-smi` 작동 확인
- [ ] CUDA 12.x 버전 확인
- [ ] PyTorch CUDA 사용 가능 확인

### 메모리 부족
- [ ] config.py에서 4bit 활성화
- [ ] 이미지 해상도 384로 낮춤
- [ ] inference_steps 20으로 감소

### 느린 성능
- [ ] xformers 설치 확인
- [ ] CUDA 벤치마크 활성화 확인
- [ ] GPU 사용률 확인 (nvidia-smi)

---

## 🎯 최종 확인

### 전체 시스템 테스트
```bash
# 1. GPU 확인
python gpu_monitor.py

# 2. 시스템 테스트
python test_rtx4060.py

# 3. 실제 사용
python cli.py --gpu
```

- [ ] 모든 테스트 통과
- [ ] 메모리 사용량 정상 (5.5GB 이하)
- [ ] 성능 만족 (응답 2초, 이미지 8초)

---

## 💡 최적화 옵션 체크

### 필요시 적용
- [ ] 4bit 양자화 (메모리 최대 절약)
- [ ] 이미지 해상도 조정
- [ ] Inference steps 조정
- [ ] 순차 모델 로딩

---