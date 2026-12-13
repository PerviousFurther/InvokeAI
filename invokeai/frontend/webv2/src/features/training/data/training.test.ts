import { accountLifecycle } from '@platform/state/accountLifecycle';
import { expect, it } from 'vitest';

import { prepareTraining, enqueueTraining } from './training';

it('freezes caption edits, the configured queue and sample settings for submission retries and fences prior accounts', async () => {
  const data = new FormData();
  const inputs = {
    model: 'xl',
    name: 'test',
    queue: ' ',
    install: 'on',
    repeats: '2',
    trigger: '猫',
    prompts: 'cat\n\n kitten ',
    steps: '3',
    sample: '1',
    precision: 'no',
    lr: '0.0002',
  };
  for (const [name, value] of Object.entries(inputs)) {
    data.set(name, value);
  }
  const edits = { 'a.png': '猫' };
  const request = prepareTraining(
    data,
    { source_type: 'board', board_id: 'b' },
    { fingerprint: 'f1', default_queue_id: 'dedicated' },
    edits
  );
  data.set('queue', 'other');
  edits['a.png'] = 'dog';
  expect(JSON.parse(request.body)).toMatchObject({
    queue_id: 'dedicated',
    base_model_key: 'xl',
    auto_install: true,
    idempotency_key: request.idempotencyKey,
    dataset: { source_type: 'board', board_id: 'b', repeats: 2, trigger_word: '猫' },
    dataset_fingerprint: 'f1',
    caption_overrides: { 'a.png': '猫' },
    hyperparameters: {
      learning_rate: 0.0002,
      max_train_steps: 3,
      sample_every_n_steps: 1,
      sample_prompts: ['cat', 'kitten'],
      mixed_precision: 'no',
    },
  });
  accountLifecycle.invalidate();
  await expect(enqueueTraining(request)).rejects.toMatchObject({ name: 'AccountScopeExpiredError' });
});
