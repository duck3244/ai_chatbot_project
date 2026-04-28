import { useEffect, useState } from 'react';
import { api } from '../api/client';
import type { HealthResponse } from '../types';

export function HealthBadge() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const tick = async () => {
      try {
        const r = await api.health();
        if (!cancelled) {
          setHealth(r);
          setError(false);
        }
      } catch {
        if (!cancelled) setError(true);
      }
    };
    tick();
    const id = setInterval(tick, 5000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  if (error) {
    return (
      <span className="rounded bg-rose-100 px-2 py-0.5 text-xs text-rose-700">
        서버 오프라인
      </span>
    );
  }
  if (!health) {
    return (
      <span className="rounded bg-slate-200 px-2 py-0.5 text-xs text-slate-500">
        확인 중…
      </span>
    );
  }
  const tag = health.gpu ? 'GPU' : 'CPU';
  return (
    <span className="rounded bg-emerald-100 px-2 py-0.5 text-xs text-emerald-700">
      {tag} · {health.models_loaded ? '모델 로드됨' : '대기 중'}
    </span>
  );
}
