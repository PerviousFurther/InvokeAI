import { accountLifecycle } from '@platform/state/accountLifecycle';
import { afterEach, expect, it, vi } from 'vitest';

import { readRecovery, saveRecovery } from './recovery';
import { enqueueTraining, prepareTraining } from './training';

const post = vi.hoisted(() => vi.fn());
vi.mock('@platform/transport/http', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  apiFetchJson: post,
  apiFetch: () => Promise.resolve(),
}));

afterEach(() => {
  saveRecovery(accountLifecycle.activate('alice'), null);
  accountLifecycle.invalidate();
});

it('recovers ambiguous submissions for the same account and replaces sensitive data with accepted job IDs before acknowledgement', async () => {
  const alice = accountLifecycle.activate('alice');
  const prepared = prepareTraining(
    new FormData(),
    { source_type: 'board', board_id: 'family' },
    { fingerprint: 'snapshot', default_queue_id: 'training' },
    {
      'private.png': 'portrait',
    }
  );
  post.mockRejectedValueOnce(new Error('lost response'));
  await expect(enqueueTraining(prepared)).rejects.toThrow('lost response');
  expect(readRecovery(alice)).toEqual({ body: prepared.body, idempotencyKey: prepared.idempotencyKey });
  expect(readRecovery(accountLifecycle.activate('bob'))).toBeNull();
  const next = accountLifecycle.activate('alice');
  await expect(enqueueTraining(prepared)).rejects.toMatchObject({ name: 'AccountScopeExpiredError' });
  const pending = readRecovery(next);
  if (!pending || !('body' in pending)) {
    throw new Error('Pending training lost');
  }
  post.mockResolvedValueOnce({ queue_id: 'training', item_ids: [8], batch: { batch_id: 'batch' }, enqueued: 1 });
  await enqueueTraining({ ...pending, owner: next });
  expect(post.mock.calls.map(([, init]) => init.body)).toEqual([prepared.body, prepared.body]);
  expect(readRecovery(next)).toEqual({
    idempotencyKey: prepared.idempotencyKey,
    job: { queueId: 'training', itemId: 8, batchId: 'batch' },
  });
});
