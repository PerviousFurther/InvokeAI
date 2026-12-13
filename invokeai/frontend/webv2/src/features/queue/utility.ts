import { ApiError } from '@platform/transport/http';

import { cancelQueueItem, getQueueItem, getQueueItemSummary } from './data/serverApi';

/** One-shot Queue execution interface for utility graphs such as Canvas filters. */
export {
  runUtilityGraph,
  submitUtilityGraph,
  UtilityQueueError,
  type RunUtilityGraphOptions,
  type UtilityGraphResult,
  type UtilityGraphExecutionStatus,
  type UtilityGraphSubmission,
} from './runtime/utilityGraph';

export interface UtilityJob {
  queueId: string;
  itemId: number;
  batchId: string;
}

/** Training may be scheduled on an administrator-selected queue. Keep server sessions behind Queue's boundary. */
export const readUtilityJob = async ({ queueId, itemId, batchId }: UtilityJob, signal: AbortSignal) => {
  const summary = await getQueueItemSummary(itemId, signal, queueId);
  if (!summary || summary.item_id !== itemId || summary.batch_id !== batchId) {
    throw new ApiError('Queue item no longer available', 404);
  }
  if (summary.status !== 'completed' && summary.status !== 'failed') {
    return { status: summary.status, error: null, outputs: [] };
  }
  const item = await getQueueItem(itemId, signal, queueId);
  return { status: item.status, error: item.error_message, outputs: Object.values(item.session?.results ?? {}) };
};

export const cancelUtilityJob = async ({ queueId, itemId }: UtilityJob, signal: AbortSignal): Promise<void> => {
  await cancelQueueItem(itemId, signal, queueId);
};
