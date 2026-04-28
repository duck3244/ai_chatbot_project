import { useCallback, useState } from 'react';
import { api } from '../api/client';
import type { ChatTurn } from '../types';

let nextId = 1;
const newId = () => `m${nextId++}`;

export function useChat() {
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const send = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (!trimmed || pending) return;

      const userTurn: ChatTurn = { id: newId(), role: 'user', text: trimmed };
      setTurns((prev) => [...prev, userTurn]);
      setPending(true);
      setError(null);

      try {
        const response = await api.chat(trimmed);
        const assistantTurn: ChatTurn = {
          id: newId(),
          role: 'assistant',
          text: response.response_text,
          response,
        };
        setTurns((prev) => [...prev, assistantTurn]);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setPending(false);
      }
    },
    [pending],
  );

  const clear = useCallback(async () => {
    try {
      await api.clearConversation();
    } catch {
      // Best-effort; UI clears regardless.
    } finally {
      setTurns([]);
      setError(null);
    }
  }, []);

  return { turns, pending, error, send, clear };
}
