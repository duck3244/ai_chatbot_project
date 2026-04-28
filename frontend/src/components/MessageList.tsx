import type { ChatTurn } from '../types';
import { MessageBubble } from './MessageBubble';

interface Props {
  turns: ChatTurn[];
  pending: boolean;
}

export function MessageList({ turns, pending }: Props) {
  return (
    <div className="flex flex-col gap-3">
      {turns.map((turn) => (
        <MessageBubble key={turn.id} turn={turn} />
      ))}
      {pending && (
        <div className="self-start text-xs text-slate-500">
          모델이 응답을 생성 중입니다... (이미지 생성은 30초 이상 소요될 수 있습니다)
        </div>
      )}
    </div>
  );
}
