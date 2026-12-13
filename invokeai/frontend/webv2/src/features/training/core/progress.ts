export interface Progress {
  step: number;
  total: number;
  losses: number[];
  image?: string;
}

export const advanceProgress = (current: Progress | null, message: string, preview?: string): Progress | null => {
  const match = /^LoRA step (\d+)\/(\d+) loss (\S+)$/.exec(message);
  if (!match) {
    return current;
  }
  const step = Number(match[1]);
  const total = Number(match[2]);
  const loss = Number(match[3]);
  if (
    !Number.isFinite(loss) ||
    step > total ||
    step < 1 ||
    (current && (step < current.step || total !== current.total))
  ) {
    return current;
  }
  if (current?.step === step) {
    return preview && current.image !== preview ? { ...current, image: preview } : current;
  }
  return { step, total, losses: [...(current?.losses.slice(-255) ?? []), loss], image: preview ?? current?.image };
};
