# UML 다이어그램

`backend/` + `frontend/` 분리 구조 기준의 클래스/시퀀스/상태/플로우 다이어그램. 시스템 전반은 [`ARCHITECTURE.md`](./ARCHITECTURE.md) 참조.

> Mermaid 코드 펜스를 사용합니다. GitHub, VS Code Markdown Preview, IntelliJ Markdown 모두 렌더링.

---

## 1. 클래스 다이어그램 — 백엔드 도메인

```mermaid
classDiagram
  class ChatbotController {
    +bool use_gpu
    +bool models_loaded
    +IntentClassifier intent_classifier
    +ChatbotModel|SimpleChatbot chatbot
    +StockPredictionModel stock_predictor
    +RealEstatePredictionModel real_estate_predictor
    +DiffusionModel|SimpleImageGenerator image_generator
    +__init__(use_gpu, load_models_on_init)
    +load_all_models()
    +process_message(text) Dict
    +clear_conversation()
    -_handle_general_chat(text) Dict
    -_handle_prediction(text, entities) Dict
    -_handle_image_generation(text, entities) Dict
    -_format_prediction_text(pred, type) str
  }

  class IntentClassifier {
    +Dict intent_keywords
    +Dict thresholds
    +classify(text) Tuple~str, float~
    +extract_entities(text, intent) Dict
  }

  class TransformerIntentClassifier {
    <<placeholder>>
  }

  class ChatbotModel {
    +str model_name
    +str device
    +tokenizer
    +model
    +List conversation_history
    +load_model()
    +generate_response(text) str
    +clear_history()
    +get_conversation_history() List
    -_format_conversation() str
    -_extract_assistant_response(full, prompt) str
  }

  class SimpleChatbot {
    +List conversation_history
    +generate_response(text) str
    +clear_history()
  }

  class DiffusionModel {
    +str model_name
    +str device
    +pipe
    +DataProcessor data_processor
    +load_model()
    +generate_image(prompt, ..., skip_translation) Image
    +save_image(image) str
    +generate_and_save(prompt, **kw) Tuple~Image, str~
    +generate_variations(prompt, n) List~Image~
  }

  class SimpleImageGenerator {
    +generate_image(prompt) Image
    +save_image(image) str
    +generate_and_save(prompt) Tuple~Image, str~
  }

  class PredictionModel {
    +Prophet model
    +DataProcessor data_processor
    +DataFrame trained_data
    +train(data, date_col, value_col)
    +predict(periods, freq) Tuple~DataFrame, Dict~
    +predict_specific_date(date) Dict
    +get_trend_components() DataFrame
  }

  class StockPredictionModel {
    +str stock_name
    +Dict _cache
    +load_stock_data(name) DataFrame
    +predict_stock_price(name, days_ahead) Dict
  }

  class RealEstatePredictionModel {
    +str location
    +Dict _cache
    +predict_real_estate_price(location, months) Dict
  }

  class DataProcessor {
    +prepare_time_series_data(df) DataFrame
    +generate_sample_stock_data() DataFrame
    +translate_to_english(text) str
    +format_prediction_response(predictions, current) Dict
  }

  IntentClassifier <|-- TransformerIntentClassifier
  ChatbotController --> IntentClassifier : uses
  ChatbotController --> ChatbotModel : uses (gpu)
  ChatbotController --> SimpleChatbot : uses (cpu)
  ChatbotController --> DiffusionModel : uses (gpu)
  ChatbotController --> SimpleImageGenerator : uses (cpu)
  ChatbotController --> StockPredictionModel : uses
  ChatbotController --> RealEstatePredictionModel : uses
  PredictionModel <|-- StockPredictionModel
  PredictionModel <|-- RealEstatePredictionModel
  PredictionModel --> DataProcessor : uses
  DiffusionModel --> DataProcessor : uses (translate)
```

## 2. 클래스 다이어그램 — API 레이어 / Pydantic 모델

```mermaid
classDiagram
  class FastAPIApp {
    +ChatbotController controller
    +Semaphore gpu_lock
    +lifespan(app)
    +chat(req) MessageResponse
    +predict(req) JSONResponse
    +generate_image(req) Dict
    +get_image(filename) FileResponse
    +clear_conversation()
    +get_conversation_history()
    +health_check()
  }

  class MessageRequest {
    <<Pydantic>>
    +str message
    +Optional~str~ user_id
  }

  class MessageResponse {
    <<Pydantic>>
    +str intent
    +str response_text
    +Optional~str~ chatbot_response
    +Optional~str~ prediction_type
    +Optional~Dict~ prediction_result
    +Optional~str~ image_url
    +Optional~str~ prompt
  }

  class PredictionRequest {
    <<Pydantic>>
    +str type
    +str target
    +Optional~int~ days_ahead
  }

  class ImageGenerationRequest {
    <<Pydantic>>
    +str prompt
    +Optional~int~ num_inference_steps
    +Optional~float~ guidance_scale
    +Optional~int~ width
    +Optional~int~ height
    +Optional~str~ prompt_lang
  }

  FastAPIApp --> MessageRequest : POST /api/chat
  FastAPIApp --> MessageResponse : returns
  FastAPIApp --> PredictionRequest : POST /api/predict
  FastAPIApp --> ImageGenerationRequest : POST /api/generate-image
  FastAPIApp --> ChatbotController : delegates
```

## 3. 클래스 다이어그램 — 프런트엔드

```mermaid
classDiagram
  class App {
    +render() JSX
  }

  class ChatInput {
    +onSend(text) void
    +disabled bool
  }

  class MessageList {
    +turns ChatTurn[]
    +pending bool
  }

  class MessageBubble {
    +turn ChatTurn
    +render() JSX
  }

  class PredictionCard {
    +result PredictionResult
    +type PredictionType?
  }

  class ImageCard {
    +imageUrl str
    +prompt str
    +caption str?
  }

  class HealthBadge {
    +health HealthResponse?
    +error bool
    +useEffect: 5s polling
  }

  class useChat {
    <<hook>>
    +turns ChatTurn[]
    +pending bool
    +error str?
    +send(text) Promise
    +clear() Promise
  }

  class apiClient {
    <<module>>
    +chat(message) Promise~MessageResponse~
    +health() Promise~HealthResponse~
    +clearConversation() Promise
  }

  class types {
    <<module>>
    Intent
    PredictionType
    PredictionResult
    MessageResponse
    HealthResponse
    ChatTurn
  }

  App --> useChat : uses
  App --> ChatInput
  App --> MessageList
  App --> HealthBadge
  MessageList --> MessageBubble
  MessageBubble --> PredictionCard : intent=prediction
  MessageBubble --> ImageCard : intent=image_generation
  useChat --> apiClient : calls
  HealthBadge --> apiClient : polls
  apiClient ..> types : uses
```

## 4. 시퀀스 다이어그램 — 일반 채팅

```mermaid
sequenceDiagram
  autonumber
  actor User
  participant UI as React App
  participant Hook as useChat
  participant Cli as apiClient
  participant Vite as Vite Proxy<br/>(dev only)
  participant API as FastAPI
  participant Lock as gpu_lock
  participant Ctrl as ChatbotController
  participant IC as IntentClassifier
  participant CM as ChatbotModel

  User->>UI: 입력 + Enter
  UI->>Hook: send("안녕")
  Hook->>Cli: chat("안녕")
  Cli->>Vite: POST /api/chat
  Vite->>API: forward
  API->>Lock: acquire (Semaphore=1)
  API->>+Ctrl: to_thread(process_message)
  Ctrl->>IC: classify("안녕")
  IC-->>Ctrl: ("general_chat", 1.0)
  Ctrl->>CM: generate_response("안녕")
  CM-->>Ctrl: "안녕하세요..."
  Ctrl-->>-API: dict(intent, response_text, ...)
  API->>Lock: release
  API->>API: filter MessageResponse fields
  API-->>Cli: 200 JSON
  Cli-->>Hook: MessageResponse
  Hook->>UI: setTurns([...prev, assistant])
  UI->>User: 말풍선 렌더
```

## 5. 시퀀스 다이어그램 — 주식 예측 (캐시 hit/miss)

```mermaid
sequenceDiagram
  autonumber
  participant API as FastAPI
  participant Ctrl as ChatbotController
  participant IC as IntentClassifier
  participant SP as StockPredictionModel
  participant DP as DataProcessor
  participant PR as Prophet

  API->>Ctrl: process_message("현대자동차 주가...")
  Ctrl->>IC: classify
  IC-->>Ctrl: ("prediction", 0.x)
  Ctrl->>IC: extract_entities
  Note right of IC: STOCK_ALIASES 매칭<br/>'현대자동차' / '현대차' → '현대자동차'
  IC-->>Ctrl: {stock_name: "현대자동차"}
  Ctrl->>SP: predict_stock_price("현대자동차", 7)

  alt cache hit
    SP-->>Ctrl: cached summary
  else cache miss
    SP->>DP: generate_sample_stock_data()
    DP-->>SP: DataFrame
    SP->>PR: fit + predict (~5-10s)
    PR-->>SP: forecast
    SP->>SP: _cache[(name, 7)] = summary
    SP-->>Ctrl: summary
  end

  Ctrl-->>API: dict(intent=prediction,<br/>prediction_type=stock,<br/>prediction_result=...)
```

## 6. 시퀀스 다이어그램 — 이미지 생성

```mermaid
sequenceDiagram
  autonumber
  participant UI as React App
  participant API as FastAPI
  participant Lock as gpu_lock
  participant SD as DiffusionModel
  participant DP as DataProcessor
  participant FS as outputs/images/

  UI->>API: POST /api/chat {message:"고양이 그림"}
  API->>Lock: acquire
  API->>SD: to_thread(generate_and_save)

  alt 한국어 + skip_translation=False
    SD->>DP: translate_to_english(prompt)
    DP-->>SD: 'cat ...'
  end

  SD->>SD: pipe(prompt, ...) (~30s on 4060)
  SD->>FS: save generated_YYYYMMDD_HHMMSS.png
  FS-->>SD: filepath
  SD-->>API: (PIL.Image, filepath)
  API->>Lock: release
  API->>API: image_path → image_url=/api/image/<basename>
  API->>API: drop non-serializable PIL.Image<br/>(MessageResponse 필드만 통과)
  API-->>UI: 200 MessageResponse(image_url=...)
  UI->>API: GET /api/image/<basename>
  API->>API: Path.resolve()<br/>+ relative_to(base) 검사
  API-->>UI: 200 PNG + Cache-Control: immutable
```

## 7. 상태 다이어그램 — `gpu_lock` (Semaphore=1)

```mermaid
stateDiagram-v2
  [*] --> Idle
  Idle --> Held : acquire()<br/>(첫 chat/generate-image 진입)
  Held --> Idle : release()<br/>(응답 직전)
  Held --> Queued : 다른 요청 대기
  Queued --> Held : 앞 요청 release
  note right of Held
    GPU 작업이 to_thread에서 실행 중.
    이벤트 루프는 비어있으니
    /api/health 등은 정상 응답.
  end note
```

## 8. 인텐트 결정 플로우

```mermaid
flowchart TD
  Start(["메시지 도착"]) --> KW["INTENT_KEYWORDS<br/>매칭 카운트"]
  KW --> MaxScore{"최댓값 == 0?"}
  MaxScore -- 예 --> GC["general_chat<br/>confidence=1.0"]
  MaxScore -- 아니오 --> Pick["prediction이 동점이면 우선"]
  Pick --> ConfCalc["confidence = clamp(<br/>scores/keywords*4, 0.55, 0.95)"]
  ConfCalc --> Route{"intent"}
  Route -- prediction --> Predict["entities = #123;<br/>query: full text,<br/>stock_name: alias 매칭<br/>#125;"]
  Route -- image_generation --> Image["entities.prompt =<br/>'그림/그려줘/...' 제거"]
  Route -- general_chat --> GC
  Predict --> ReBranch{"부동산 키워드<br/>'부동산/아파트/집'<br/>포함?"}
  ReBranch -- 예 --> RE["real_estate"]
  ReBranch -- 아니오 --> ST["stock"]
```

## 9. 컴포넌트 배포 다이어그램

```mermaid
flowchart LR
  subgraph DevHost["개발 호스트"]
    direction LR
    DevVite["Vite dev :5173"]
    DevUv["uvicorn :8000<br/>(py39_pt)"]
    DevVite -- "/api proxy" --> DevUv
  end

  subgraph ProdHost["프로덕션 호스트"]
    direction LR
    Sysd["systemd<br/>ai-chatbot.service"]
    ProdUv["uvicorn :8000"]
    ProdStatic["StaticFiles<br/>backend/static/"]
    Sysd --> ProdUv
    ProdUv --> ProdStatic
  end

  Browser1["개발자 브라우저"] --> DevVite
  Browser2["사용자 브라우저"] --> ProdUv
```

---

## 참고

- 시그니처는 `backend/`의 실제 코드를 기준 (2026-04-28 분리 직후 + P0~P3 패치 반영).
- 다이어그램이 코드와 어긋나기 시작하면 **코드 쪽이 정답**입니다 — 본 문서는 그 시점의 스냅샷.
- 추가 다이어그램이 필요하면 의도(예: ER, 배포 흐름, CI 등)와 함께 요청해 주세요.
