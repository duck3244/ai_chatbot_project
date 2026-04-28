# 시스템 아키텍처

이 문서는 `backend/` + `frontend/` 분리 구조 (2026-04-28 재편) 기준의 현재 아키텍처를 설명합니다. 클래스/시퀀스 다이어그램은 별도로 [`UML.md`](./UML.md)에 있습니다.

---

## 1. 개요

자연어 대화를 받아 의도(intent)를 분류한 뒤 (1) 일반 대화, (2) 시계열 예측(주식·부동산), (3) 이미지 생성 중 한 갈래로 라우팅하는 챗봇입니다. 단일 RTX 4060 8GB GPU에서 KoGPT2 + Stable Diffusion + Prophet을 함께 운영하는 게 제약 조건입니다.

- **백엔드**: FastAPI(Python 3.9, miniconda env `py39_pt`), 단일 uvicorn 프로세스
- **프런트엔드**: React 18 + Vite 6 + Tailwind 3.4 + TypeScript 5
- **배포 정책**: Docker / Nginx **미사용**. 단일 uvicorn이 `/api/*`와 빌드된 SPA(`backend/static/`)를 동시 서빙. 프로세스는 `systemd` 관리.

## 2. 기술 스택

| 레이어 | 구성 |
|---|---|
| LLM | KoGPT2 (`skt/kogpt2-base-v2`, fp16) — 대화 |
| Diffusion | Stable Diffusion 1.4 (`CompVis/stable-diffusion-v1-4`, fp16, attention/VAE slicing, xformers) — 이미지 |
| 시계열 | Prophet 1.1.5 — 예측 |
| Intent | 키워드 기반 점수 (`utils/intent_classifier.py`) |
| API | FastAPI 0.115, Pydantic v2, uvicorn |
| 프런트 | React 18.3, Vite 6.0, Tailwind 3.4, TypeScript 5.7 |

## 3. 시스템 컴포넌트

```mermaid
flowchart LR
  subgraph Client["브라우저"]
    UI["React SPA<br/>(Vite dev :5173 또는 동일 호스트 prod)"]
  end

  subgraph Backend["uvicorn (:8000) / py39_pt"]
    API["api_server.py<br/>FastAPI 라우트"]
    LIFE["lifespan<br/>이미지 cleanup<br/>(eager-load 옵션)"]
    CTRL["main.py<br/>ChatbotController"]
    INTENT["IntentClassifier<br/>(키워드 점수)"]
    CHAT["ChatbotModel<br/>(KoGPT2)"]
    SD["DiffusionModel<br/>(SD 1.4)"]
    PRED["StockPredictionModel /<br/>RealEstatePredictionModel<br/>(Prophet + 캐시)"]
    LOCK[["asyncio.Semaphore(1)<br/>= GPU 직렬화"]]
    STATIC["StaticFiles<br/>backend/static/"]
    OUT["outputs/images/"]
  end

  subgraph Disk["로컬 디스크"]
    HF["~/.cache/huggingface<br/>(모델 가중치)"]
    OUT
  end

  UI -- "/api/* (dev: vite proxy)" --> API
  UI -. "/ (prod: SPA)" .-> STATIC
  API --> LIFE
  API --> CTRL
  CTRL --> INTENT
  CTRL --> CHAT
  CTRL --> SD
  CTRL --> PRED
  API -. uses .-> LOCK
  CHAT --> HF
  SD --> HF
  SD --> OUT
  API -- "GET /api/image/{name}" --> OUT
```

## 4. 디렉토리 구조

```
ai_chatbot_project/
├── backend/                      # FastAPI 애플리케이션
│   ├── api_server.py             # 라우트 + lifespan + GPU semaphore + StaticFiles 마운트
│   ├── main.py                   # ChatbotController (intent 라우팅)
│   ├── cli.py                    # 대안 CLI 인터페이스
│   ├── config.py                 # 모델/경로/CORS/임계값
│   ├── models/                   # ML 모델 래퍼
│   │   ├── chatbot_model.py      # KoGPT2 / SimpleChatbot
│   │   ├── diffusion_model.py    # SD 1.4 / SimpleImageGenerator
│   │   └── prediction_model.py   # Prophet 기반, _cache 보유
│   ├── utils/
│   │   ├── intent_classifier.py  # 키워드 + alias 매칭
│   │   └── data_processor.py     # 시계열/번역 헬퍼
│   ├── outputs/images/           # 생성 이미지
│   ├── requirements.txt
│   └── (배포 시) static/          # 빌드된 SPA가 복사되는 위치
├── frontend/                     # React 18 + Vite 6 + Tailwind 3.4
│   ├── src/
│   │   ├── App.tsx
│   │   ├── api/client.ts
│   │   ├── hooks/useChat.ts
│   │   ├── components/
│   │   │   ├── ChatInput.tsx
│   │   │   ├── MessageList.tsx
│   │   │   ├── MessageBubble.tsx
│   │   │   ├── PredictionCard.tsx
│   │   │   ├── ImageCard.tsx
│   │   │   └── HealthBadge.tsx
│   │   └── types.ts
│   ├── vite.config.ts            # /api → :8000 dev proxy
│   ├── tailwind.config.js
│   └── tsconfig.json
├── deploy/                       # systemd unit + 배포 가이드
│   ├── ai-chatbot.service
│   └── README.md
└── docs/                         # 본 문서들
    ├── ARCHITECTURE.md
    └── UML.md
```

## 5. 요청 흐름 (런타임)

### 5-1. 채팅 요청 (`POST /api/chat`)

```mermaid
sequenceDiagram
  autonumber
  participant U as 브라우저(useChat)
  participant V as Vite proxy (dev only)
  participant A as FastAPI
  participant L as gpu_lock<br/>(Semaphore)
  participant C as ChatbotController
  participant K as KoGPT2 / SD / Prophet

  U->>V: POST /api/chat {message}
  V->>A: POST /api/chat (forward)
  A->>L: acquire()
  A->>+C: asyncio.to_thread(<br/>process_message)
  C->>C: IntentClassifier.classify
  C->>K: 모델 호출 (필요 시 lazy load)
  K-->>C: 결과
  C-->>-A: dict (intent, ...)
  A->>L: release()
  A->>A: image_path → image_url 변환,<br/>MessageResponse 필드만 통과
  A-->>U: 200 MessageResponse
```

핵심 포인트:
- 동기 모델 호출은 `asyncio.to_thread`로 격리해 이벤트 루프를 막지 않음.
- `gpu_lock = asyncio.Semaphore(1)`로 GPU 동시 사용을 직렬화 → VRAM 충돌 방지.
- 응답 직전 `image_path`(서버 절대경로)를 `/api/image/<basename>` URL로 정규화.

### 5-2. 이미지 조회 (`GET /api/image/{filename}`)

```mermaid
sequenceDiagram
  autonumber
  participant U as 브라우저
  participant A as FastAPI
  participant FS as outputs/images/

  U->>A: GET /api/image/foo.png
  A->>A: Path.resolve()<br/>+ relative_to(base) 체크
  alt 경로가 base 외부
    A-->>U: 404
  else 정상
    A->>FS: read foo.png
    FS-->>A: bytes
    A-->>U: 200 + Cache-Control: immutable, max-age=1y
  end
```

## 6. Intent 라우팅

```mermaid
flowchart TD
  IN["사용자 메시지"] --> CLF{IntentClassifier<br/>키워드 점수}
  CLF -->|prediction| PRED_BR{부동산 키워드<br/>포함?}
  CLF -->|image_generation| IMG[DiffusionModel.generate_and_save]
  CLF -->|general_chat| CHAT[ChatbotModel.generate_response]
  PRED_BR -->|예| RE[RealEstatePredictionModel<br/>predict_real_estate_price]
  PRED_BR -->|아니오| ST[StockPredictionModel<br/>predict_stock_price<br/>+ alias 정규화]
```

`IntentClassifier`는 `INTENT_KEYWORDS`로 prediction/image_generation 키워드를 카운트하고, 매칭 없으면 `general_chat`. prediction일 때 `STOCK_ALIASES`로 종목명을 정규화 (예: "현대자동차"/"현대차" → 표시명 "현대자동차").

## 7. 환경 변수

| 이름 | 기본 | 의미 |
|---|---|---|
| `CHATBOT_USE_GPU` | CUDA 가용 시 1 | 0이면 SimpleChatbot/SimpleImageGenerator로 fallback |
| `CHATBOT_EAGER_LOAD` | 0 | 1이면 lifespan에서 모든 모델 prewarm (콜드 스타트 제거) |
| `CHATBOT_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | CSV. 빈 값이면 same-origin only |
| `CHATBOT_IMAGE_TTL_DAYS` | 7 | startup 시 이보다 오래된 생성 이미지 삭제 (0이면 비활성) |
| `CHATBOT_LOG_LEVEL` | INFO | `logging.basicConfig` 레벨 |

## 8. 배포 토폴로지

### 개발 (dev)

```
[브라우저] → http://localhost:5173 → Vite (HMR + SPA)
                                  ↓ /api/* (proxy)
                                  → http://localhost:8000 (uvicorn)
```

CORS는 `CHATBOT_CORS_ORIGINS=http://localhost:5173`으로 허용.

### 프로덕션 (Docker/Nginx 미사용)

```
[브라우저] → http://host:8000
              ├─ /api/*  → FastAPI 라우트
              └─ /        → backend/static/ (StaticFiles, vite build 결과)
```

- 빌드 절차: `cd frontend && npm run build` → `dist/`를 `backend/static/`에 복사
- `api_server.py` 마지막에서 `backend/static/` 존재 시 자동으로 `app.mount("/", StaticFiles(html=True))`
- `api_server.py`보다 먼저 등록된 `/api/*` 라우트가 우선 매칭되므로 SPA가 API를 가리지 않음
- 프로세스 관리: `deploy/ai-chatbot.service` (systemd). 로그는 journald (`journalctl -u ai-chatbot -f`)

HTTPS가 필요해지면 Caddy 또는 Cloudflare Tunnel을 외부에 두는 것을 권장. (Nginx 정책상 제외)

## 9. 동시성 및 자원 결정

| 결정 | 이유 |
|---|---|
| `Semaphore(1)`로 GPU 직렬화 | 8GB VRAM에 KoGPT2(~500MB) + SD 1.4(~2.5GB)이 동시 추론하면 OOM 위험. 큐가 단순한 게 안정. |
| 동기 모델 호출을 `asyncio.to_thread`에서 실행 | SD 한 번 호출이 30~60초. 이벤트 루프에 두면 헬스체크/CORS preflight까지 멈춤. |
| Prophet 결과를 `(target, horizon)` 캐시 | sample data가 매 호출마다 새로 생성돼 결과가 비결정적이고, fit 비용 ~5–10초. |
| 모델은 lazy load (eager는 옵션) | 개발 편의성. 운영에서는 `CHATBOT_EAGER_LOAD=1` 권장. |
| 이미지 TTL 7일 | 디스크 누적 방지. startup 1회 정리. |

## 10. 보안

- `/api/image/{filename}` — `Path.resolve()` + `relative_to(base)`로 path traversal 차단.
- CORS는 화이트리스트 환경변수로만 열림. 자격 증명은 `allow_credentials=True`.
- 외부 인증/인가는 MVP 범위 외 — 내부망/로컬 사용을 가정. 외부 노출 시 Caddy/Tunnel 레이어에서 추가 처리 필요.

## 11. 알려진 한계 및 후속 작업

- **챗봇 품질**: KoGPT2는 학습 데이터 시점이 오래되어 응답이 어색할 수 있음. 후보: Polyglot-Ko 1.3B, KULLM 등.
- **다중 사용자 히스토리**: `ChatbotModel.conversation_history`가 컨트롤러 싱글톤 내 인메모리 1개. `MessageRequest.user_id`는 정의만 되어 있고 미사용. 다중 사용자 대응 필요 시 세션 키로 분리.
- **번역**: 한→영 번역이 18개 단어 dict 치환에 불과. 영문 입력 토글(`prompt_lang='en'`)은 도입됨. 더 좋은 번역기는 후속.
- **부동산 location 추출**: 발화 전체가 location으로 들어감. NER 보강 필요.
- **로깅**: `api_server.py`만 표준 logging. 다른 모듈은 `print()` 잔존.
- **타입 동기화**: 프런트 `types.ts`는 손으로 작성. 추후 `openapi-typescript`로 자동 생성 권장 (`npm run gen:types`).
