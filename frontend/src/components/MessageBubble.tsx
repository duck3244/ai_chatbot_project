import type { ChatTurn } from '../types';
import { PredictionCard } from './PredictionCard';
import { ImageCard } from './ImageCard';

interface Props {
  turn: ChatTurn;
}

export function MessageBubble({ turn }: Props) {
  if (turn.role === 'user') {
    return (
      <div className="self-end max-w-[80%] rounded-2xl bg-slate-900 px-4 py-2 text-sm text-white">
        {turn.text}
      </div>
    );
  }

  const r = turn.response;
  if (r?.intent === 'prediction' && r.prediction_result) {
    return (
      <PredictionCard
        result={r.prediction_result}
        type={r.prediction_type ?? undefined}
      />
    );
  }
  if (r?.intent === 'image_generation' && r.image_url) {
    return (
      <ImageCard
        imageUrl={r.image_url}
        prompt={r.prompt ?? ''}
        caption={turn.text}
      />
    );
  }

  return (
    <div className="self-start max-w-[80%] rounded-2xl bg-white px-4 py-2 text-sm text-slate-900 shadow whitespace-pre-wrap">
      {turn.text}
    </div>
  );
}
