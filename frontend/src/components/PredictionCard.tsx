import type { PredictionResult, PredictionType } from '../types';

interface Props {
  result: PredictionResult;
  type?: PredictionType;
}

const fmt = (n: number) =>
  n.toLocaleString('ko-KR', { maximumFractionDigits: 0 });

export function PredictionCard({ result, type }: Props) {
  const isStock = type === 'stock';
  const target = isStock ? result.stock_name : result.location;
  const horizon = isStock ? result.prediction_date : result.prediction_period;
  const up = result.change_percent >= 0;

  return (
    <div className="self-start max-w-[90%] rounded-2xl bg-white p-4 shadow">
      <div className="mb-2 text-xs font-medium uppercase tracking-wider text-slate-500">
        {isStock ? '주식 예측' : '부동산 예측'} · {target ?? '—'}
      </div>
      <div className="grid grid-cols-2 gap-3 text-sm">
        <div>
          <div className="text-slate-500">현재</div>
          <div className="font-semibold">{fmt(result.current_value)}원</div>
        </div>
        <div>
          <div className="text-slate-500">예측</div>
          <div className="font-semibold">{fmt(result.predicted_value)}원</div>
        </div>
        <div className="col-span-2">
          <div className="text-slate-500">변동률</div>
          <div
            className={`font-semibold ${up ? 'text-emerald-600' : 'text-rose-600'}`}
          >
            {up ? '+' : ''}
            {result.change_percent.toFixed(2)}% ({result.direction})
          </div>
        </div>
        <div className="col-span-2">
          <div className="text-slate-500">신뢰구간</div>
          <div className="font-mono text-xs text-slate-700">
            {fmt(result.confidence_lower)} ~ {fmt(result.confidence_upper)}
          </div>
        </div>
        {horizon && (
          <div className="col-span-2 text-xs text-slate-500">
            기준: {horizon}
          </div>
        )}
      </div>
    </div>
  );
}
