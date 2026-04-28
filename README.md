# AI Chatbot — Prediction & Image Generation

자연어 입력을 의도(intent)별로 라우팅하는 챗봇입니다. 일반 대화는 KoGPT2, 시계열 예측은 Prophet, 이미지 생성은 Stable Diffusion이 담당합니다. RTX 4060 8GB 환경 기준으로 최적화되어 있습니다.

- 백엔드: FastAPI (miniconda env `py39_pt`, Python 3.9)
- 프런트엔드: React 18 + Vite 6 + Tailwind 3.4 + TypeScript 5
- 배포: 단일 uvicorn 프로세스 + systemd. Docker / Nginx **미사용**.

자세한 구조는 [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md), 다이어그램은 [`docs/UML.md`](./docs/UML.md) 참조.

![Demo](./demo.png)

---

## 디렉토리 구조

```
ai_chatbot_project/
├── backend/                  # FastAPI + 모델 래퍼
│   ├── api_server.py         # 라우트, lifespan, GPU semaphore, StaticFiles 마운트
│   ├── main.py               # ChatbotController (intent 라우팅)
│   ├── cli.py                # 대안 CLI
│   ├── config.py             # 모델/경로/CORS 설정
│   ├── models/               # chatbot / diffusion / prediction
│   ├── utils/                # intent_classifier / data_processor
│   ├── outputs/images/       # 생성 이미지 저장소
│   └── requirements.txt
├── frontend/                 # React SPA
│   ├── src/
│   │   ├── App.tsx
│   │   ├── api/client.ts
│   │   ├── hooks/useChat.ts
│   │   ├── components/       # ChatInput, MessageList, *Card, HealthBadge
│   │   └── types.ts
│   ├── vite.config.ts        # /api → :8000 dev proxy
│   └── tailwind.config.js
├── deploy/                   # systemd unit + 배포 가이드
│   ├── ai-chatbot.service
│   └── README.md
└── docs/
    ├── ARCHITECTURE.md
    └── UML.md
```

## 사용 모델

| 역할 | 모델 | 크기 / VRAM |
|---|---|---|
| 챗봇 | `skt/kogpt2-base-v2` (fp16) | 125M / ~500MB |
| 이미지 생성 | `CompVis/stable-diffusion-v1-4` (fp16, slicing, xformers) | 860M / ~2.5GB |
| 예측 | Prophet 1.1.5 | CPU |

GPU 미가용 시 `SimpleChatbot` / `SimpleImageGenerator`로 fallback (의도 라우팅·API는 그대로 동작).

## 빠른 시작

### 사전 요건

- miniconda 환경 `py39_pt` (Python 3.9 + PyTorch + CUDA 12.x). `backend/requirements.txt` 참고.
- Node 18 + npm 10 (Vite 6 / Tailwind 3.4 호환 핀).

### 백엔드

```bash
conda activate py39_pt
cd backend
python api_server.py        # http://localhost:8000  (Swagger: /docs)
```

기본은 lazy load — 첫 채팅에서 KoGPT2 로드, 첫 이미지 생성에서 SD 로드. 콜드 스타트가 싫다면 `CHATBOT_EAGER_LOAD=1`.

### 프런트엔드 (개발)

```bash
cd frontend
npm install
npm run dev                 # http://localhost:5173
```

Vite가 `/api/*`를 `:8000`으로 자동 프록시합니다. 백엔드/프런트가 같은 머신에 떠 있으면 추가 설정 없이 동작.

### CLI 모드 (선택)

```bash
cd backend
python cli.py               # GPU 기본
python cli.py --cpu         # 룰 기반 stub만 사용
python cli.py --demo        # 샘플 대화 자동 실행
```

## 환경 변수

| 이름 | 기본 | 의미 |
|---|---|---|
| `CHATBOT_USE_GPU` | CUDA 가용 시 1 | 0이면 CPU/Simple 모드 |
| `CHATBOT_EAGER_LOAD` | 0 | 1이면 시작 시 모든 모델 prewarm |
| `CHATBOT_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | CSV. 빈 값이면 same-origin only |
| `CHATBOT_IMAGE_TTL_DAYS` | 7 | startup에서 이보다 오래된 이미지 자동 삭제 (0이면 비활성) |
| `CHATBOT_LOG_LEVEL` | INFO | `logging.basicConfig` 레벨 |

## API 요약

| 라우트 | 메서드 | 설명 |
|---|---|---|
| `/api/health` | GET | `{status, models_loaded, gpu}` |
| `/api/chat` | POST | `{message}` → intent 라우팅 후 `MessageResponse` |
| `/api/predict` | POST | `{type, target, days_ahead}` 직접 예측 |
| `/api/generate-image` | POST | `{prompt, prompt_lang?, ...}` 직접 이미지 생성 |
| `/api/image/{filename}` | GET | 생성 이미지 (path traversal 방어 + immutable cache) |
| `/api/conversation` | DELETE | 대화 히스토리 초기화 |
| `/api/history` | GET | 현재 히스토리 조회 |

요청/응답 스키마 전문은 백엔드 기동 후 `http://localhost:8000/docs`. 프런트 타입은 `npm run gen:types`로 OpenAPI에서 자동 생성 가능.

### `MessageResponse` (요약)

```ts
interface MessageResponse {
  intent: 'general_chat' | 'prediction' | 'image_generation';
  response_text: string;
  chatbot_response?: string;
  prediction_type?: 'stock' | 'real_estate';
  prediction_result?: PredictionResult;
  image_url?: string;        // /api/image/<basename>
  prompt?: string;
}

interface PredictionResult {
  current_value: number;
  predicted_value: number;
  change_percent: number;
  direction: string;
  confidence_lower: number;
  confidence_upper: number;
  stock_name?: string;       // prediction_type === 'stock'
  location?: string;         // prediction_type === 'real_estate'
  prediction_date?: string;
  prediction_period?: string;
}
```

## 동시성 / 보안 결정

- `asyncio.Semaphore(1)`로 GPU 호출을 직렬화 → 8GB VRAM에서 OOM 방지.
- 모델 호출은 `asyncio.to_thread`로 격리 → 30~60초짜리 SD 추론이 이벤트 루프를 막지 않음.
- `/api/image/{filename}`은 `Path.resolve()` + `relative_to(base)`로 path traversal 차단.
- CORS는 환경변수 화이트리스트로만 열림.

## 배포 (Docker/Nginx 미사용)

빌드된 SPA를 백엔드가 그대로 서빙합니다.

```bash
# 1) 프런트 빌드 → 백엔드 static/ 으로 복사
cd frontend && npm ci && npm run build
rm -rf ../backend/static && cp -r dist ../backend/static

# 2) systemd 등록
sudo cp deploy/ai-chatbot.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ai-chatbot.service

# 상태/로그
systemctl status ai-chatbot --no-pager
journalctl -u ai-chatbot -f
```

`backend/static/`이 존재하면 `api_server.py`가 자동으로 `StaticFiles` 마운트를 추가합니다. 자세한 내용은 [`deploy/README.md`](./deploy/README.md).

HTTPS가 필요해지면 Caddy 또는 Cloudflare Tunnel 권장 (Nginx 정책 외).

## 모델 업그레이드 옵션

`backend/config.py`의 `CHATBOT_MODEL.name`을 바꾸면 다른 인스트럭션 튠 모델로 교체할 수 있습니다.

```python
CHATBOT_MODEL = {
    # 옵션 A: TinyLlama (균형) — ~2GB VRAM
    'name': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',

    # 옵션 B: Korean Llama 3 (품질) — 4-bit 시 ~6GB
    # 'name': 'beomi/Llama-3-Open-Ko-8B',
}
```

`ChatbotModel`은 GPT2 계열과 Llama 계열 프롬프트 포맷을 자동 분기합니다.

## 알려진 한계

- **챗봇 품질**: KoGPT2는 학습 시점이 오래되어 응답이 어색할 수 있음. 위 업그레이드 옵션 참고.
- **다중 사용자 히스토리**: `MessageRequest.user_id`는 정의만 되어 있고 미사용. 현재는 단일 세션 가정.
- **번역**: 한→영 번역이 18단어 dict 치환 수준. 영문 프롬프트는 `POST /api/generate-image`의 `prompt_lang: "en"`으로 우회 가능.
- **부동산 location 추출**: 발화 전체가 location으로 들어감. 종목명은 `STOCK_ALIASES`로 정규화 (예: "현대자동차" / "현대차" → "현대자동차"). 부동산은 추후 NER 보강 필요.

## 라이선스

MIT — 자세한 사항은 [`LICENSE`](./LICENSE) 참조.
