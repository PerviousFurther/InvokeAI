import type { components } from '@api/schema';
import type { UtilityJob } from '@features/queue/utility';

import { createUuid } from '@platform/browser/randomUuid';
import { assertAccountScopeCurrent, captureAccountScope, type AccountScope } from '@platform/state/accountLifecycle';
import { ApiError, apiFetch, apiFetchJson } from '@platform/transport/http';

import { readRecovery, saveRecovery, RecoveryUnavailable } from './recovery';

export type Dataset = { source_type: 'board'; board_id: string } | { source_type: 'directory'; directory: string };

const endpoint = '/api/v1/queue/lora_training';
const requestSignal = (owner: AccountScope) => AbortSignal.any([owner.signal, AbortSignal.timeout(30000)]);

export const previewDataset = (dataset: Dataset, signal: AbortSignal) =>
  apiFetchJson<components['schemas']['LoRADatasetPreview']>(`${endpoint}/dataset`, {
    method: 'POST',
    body: JSON.stringify(dataset),
    signal: AbortSignal.any([requestSignal(captureAccountScope()), signal]),
  });

export const trainingChoices = {
  optimizer: ['adamw', 'adamw8bit', 'prodigy'],
  scheduler: ['cosine', 'constant', 'linear'],
  precision: ['auto', 'bf16', 'fp16', 'no'],
} as const;

export const prepareTraining = (
  data: FormData,
  dataset: Dataset,
  preview: Pick<components['schemas']['LoRADatasetPreview'], 'fingerprint' | 'default_queue_id'>,
  overrides: Record<string, string>
) => {
  const value = (key: string) => String(data.get(key) ?? '').trim();
  const idempotencyKey = createUuid();
  const submission: components['schemas']['LoRATrainingSubmission'] = {
    idempotency_key: idempotencyKey,
    queue_id: value('queue') || preview.default_queue_id,
    output_name: value('name'),
    auto_install: data.has('install'),
    base_model_key: value('model'),
    dataset: {
      ...dataset,
      trigger_word: value('trigger'),
      default_caption: value('caption'),
      repeats: Number(value('repeats')),
    },
    dataset_fingerprint: preview.fingerprint,
    caption_overrides: overrides,
    hyperparameters: {
      rank: Number(value('rank')),
      alpha: Number(value('alpha')),
      max_train_steps: Number(value('steps')),
      resolution: Number(value('resolution')),
      learning_rate: Number(value('lr')),
      batch_size: Number(value('batch')),
      gradient_accumulation_steps: Number(value('accumulation')),
      seed: Number(value('seed')),
      optimizer: trainingChoices.optimizer.find((option) => option === value('optimizer')),
      lr_scheduler: trainingChoices.scheduler.find((option) => option === value('scheduler')),
      mixed_precision: trainingChoices.precision.find((option) => option === value('precision')),
      save_every_n_steps: Number(value('save')) || null,
      sample_every_n_steps: Number(value('sample')) || null,
      sample_prompts: value('prompts')
        .split('\n')
        .map((line) => line.trim())
        .filter(Boolean),
    },
  };
  return { owner: captureAccountScope(), body: JSON.stringify(submission), idempotencyKey };
};

export const canReplay = (error: unknown) =>
  !(error instanceof RecoveryUnavailable) &&
  (!(error instanceof ApiError) || error.status >= 500 || error.status === 408);

export const enqueueTraining = async (request: ReturnType<typeof prepareTraining>): Promise<UtilityJob> => {
  const { owner, body, idempotencyKey } = request;
  const previous = readRecovery(owner);
  if (previous && 'job' in previous) {
    return previous.job;
  }
  if (previous && previous.idempotencyKey !== idempotencyKey) {
    throw new RecoveryUnavailable();
  }
  // Write before POST. Until the accepted IDs replace it, only this exact payload may be replayed.
  saveRecovery(owner, { body, idempotencyKey });
  try {
    const result = await apiFetchJson<components['schemas']['EnqueueBatchResult']>(endpoint, {
      body,
      method: 'POST',
      signal: requestSignal(owner),
    });
    assertAccountScopeCurrent(owner);
    const itemId = result.item_ids[0];
    if (result.enqueued === 0) {
      throw new ApiError('Queue full', 409);
    }
    const batchId = result.batch.batch_id;
    if (!itemId || !batchId || !result.queue_id) {
      throw new Error('Invalid training receipt');
    }
    const job = { itemId, queueId: result.queue_id, batchId };
    const current = readRecovery(owner);
    if (current?.idempotencyKey === idempotencyKey) {
      saveRecovery(owner, { job, idempotencyKey });
      void acknowledgeTraining(request, job.queueId).catch(() => undefined);
    }
    return job;
  } catch (error) {
    assertAccountScopeCurrent(owner);
    if (error instanceof ApiError && !canReplay(error)) {
      const current = readRecovery(owner);
      if (current && 'body' in current && current.idempotencyKey === idempotencyKey) {
        saveRecovery(owner, null);
      }
    }
    throw error;
  }
};

const acknowledgeTraining = async ({ owner, idempotencyKey }: ReturnType<typeof prepareTraining>, queueId: string) => {
  assertAccountScopeCurrent(owner);
  await apiFetch(`/api/v1/queue/${encodeURIComponent(queueId)}/enqueue_batch/acknowledge`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ idempotency_key: idempotencyKey }),
    signal: requestSignal(owner),
  });
};

export const trainingOutput = (outputs: unknown[]) => {
  for (const result of outputs) {
    if (
      result &&
      typeof result === 'object' &&
      'type' in result &&
      result.type === 'lora_train_output' &&
      'output_path' in result &&
      typeof result.output_path === 'string'
    ) {
      return {
        path: result.output_path,
        modelKey: 'model_key' in result && typeof result.model_key === 'string' ? result.model_key : null,
      };
    }
  }
  return null;
};
