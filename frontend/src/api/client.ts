import type { HealthResponse, MessageResponse } from '../types';

// Dev: relative paths hit Vite which proxies /api → :8000.
// Prod: same-origin (FastAPI StaticFiles serves SPA + /api on the same host).
const BASE = '';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => res.statusText);
    throw new Error(`${res.status} ${detail}`);
  }
  return (await res.json()) as T;
}

export const api = {
  chat: (message: string) =>
    request<MessageResponse>('/api/chat', {
      method: 'POST',
      body: JSON.stringify({ message }),
    }),
  health: () => request<HealthResponse>('/api/health'),
  clearConversation: () =>
    request<{ message: string }>('/api/conversation', { method: 'DELETE' }),
};
