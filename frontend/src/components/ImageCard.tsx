interface Props {
  imageUrl: string;
  prompt: string;
  caption?: string;
}

export function ImageCard({ imageUrl, prompt, caption }: Props) {
  return (
    <div className="self-start max-w-[90%] rounded-2xl bg-white p-3 shadow">
      <img src={imageUrl} alt={prompt} className="w-full rounded-lg" />
      <div className="mt-2 text-xs text-slate-500">프롬프트: {prompt}</div>
      {caption && <div className="mt-1 text-xs text-slate-400">{caption}</div>}
    </div>
  );
}
