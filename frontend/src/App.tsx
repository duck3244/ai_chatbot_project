import { useChat } from './hooks/useChat';
import { ChatInput } from './components/ChatInput';
import { MessageList } from './components/MessageList';
import { HealthBadge } from './components/HealthBadge';

export function App() {
  const { turns, pending, error, send, clear } = useChat();

  return (
    <div className="mx-auto flex h-screen max-w-3xl flex-col p-4">
      <header className="mb-3 flex items-center justify-between">
        <h1 className="text-lg font-semibold text-slate-800">AI 챗봇</h1>
        <div className="flex items-center gap-2">
          <HealthBadge />
          <button
            onClick={clear}
            className="rounded border border-slate-300 px-2 py-1 text-xs text-slate-600 hover:bg-slate-200"
          >
            대화 초기화
          </button>
        </div>
      </header>

      <div className="flex-1 overflow-y-auto rounded-xl bg-slate-50 p-4">
        {turns.length === 0 ? (
          <div className="text-sm text-slate-400">
            예: "삼성전자 주가 다음 주 예측해줘", "고양이 그림 그려줘"
          </div>
        ) : (
          <MessageList turns={turns} pending={pending} />
        )}
      </div>

      {error && (
        <div className="mt-2 rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-700">
          오류: {error}
        </div>
      )}

      <div className="mt-3">
        <ChatInput onSend={send} disabled={pending} />
      </div>
    </div>
  );
}
