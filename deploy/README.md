# Deployment (Docker/Nginx 미사용)

단일 `uvicorn` 프로세스가 API와 빌드된 프런트(`frontend/dist`)를 모두 서빙합니다.
프로세스는 `systemd`가 관리하고, 로그는 journald로 들어갑니다.

## 1) 1회성 배포 준비

```bash
# 프런트 빌드
cd frontend
npm ci
npm run build
rm -rf ../backend/static
cp -r dist ../backend/static

# 백엔드 의존성 (이미 설치된 경우 생략 가능)
cd ../backend
conda run -n py39_pt pip install -r requirements.txt
```

`backend/static/`이 존재하면 `api_server.py`가 자동으로 `StaticFiles` 마운트를
추가해 `/`에서 SPA를 서빙합니다. `/api/*`는 상위 라우트라 영향을 받지 않습니다.

## 2) systemd 등록

```bash
sudo cp deploy/ai-chatbot.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ai-chatbot.service

# 상태 / 로그
systemctl status ai-chatbot --no-pager
journalctl -u ai-chatbot -f
```

서비스 파일의 환경 변수는 그대로 사용 가능. 노트:

- `CHATBOT_USE_GPU=1` → CUDA 사용 (`0`이면 CPU stub 모드)
- `CHATBOT_EAGER_LOAD=1` → 시작 시 모든 모델 prewarm (콜드 스타트 제거, 부팅 ~30초 지연)
- `CHATBOT_CORS_ORIGINS` → 빈 값이면 same-origin만 (StaticFiles로 같이 서빙). dev에서는 `http://localhost:5173`을 콤마 구분으로 추가

## 3) 재배포 (코드 변경 시)

```bash
cd /home/duck/PycharmProjects/ai_chatbot_project
git pull
cd frontend && npm ci && npm run build && rm -rf ../backend/static && cp -r dist ../backend/static
sudo systemctl restart ai-chatbot
```

## 4) HTTPS가 필요해지면 (선택)

Nginx 미사용 정책. 추천 옵션:

- **Caddy** — 단일 바이너리 + Let's Encrypt 자동 갱신. 리버스 프록시지만 nginx와는 무관.
- **Cloudflare Tunnel** — 포트 개방 없이 외부 노출.
- **uvicorn 직접 TLS** (`--ssl-keyfile/--ssl-certfile`) — 가장 단순하지만 인증서 갱신은 cron + certbot 수동 처리.

내부망/로컬 MVP라면 HTTP 그대로도 충분합니다.
