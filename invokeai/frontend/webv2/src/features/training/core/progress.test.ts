import { expect, it } from 'vitest';

import { advanceProgress } from './progress';

it('keeps the most recent sample without duplicating loss values on preview replay', () => {
  const step = advanceProgress(null, 'LoRA step 1/4 loss 3.2e-05');
  const sampled = advanceProgress(step, 'LoRA step 1/4 loss 3.2e-05', 'sample');
  const next = advanceProgress(sampled, 'LoRA step 2/4 loss 0.4');
  expect(next).toEqual({ step: 2, total: 4, losses: [0.000032, 0.4], image: 'sample' });
  expect(advanceProgress(next, 'LoRA step 1/4 loss 0.4', 'old')).toBe(next);
  expect(advanceProgress(next, 'LoRA step 3/4 loss NaN')).toBe(next);
});
