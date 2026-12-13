import type { InvocationProgressEvent, QueueItemStatusChangedEvent } from '@features/queue/contracts';
import type { UtilityJob } from '@features/queue/utility';

import { Box, HStack, Image, Stack, Text } from '@chakra-ui/react';
import { refreshModels, useModelsSelector } from '@features/models';
import { cancelUtilityJob, readUtilityJob } from '@features/queue/utility';
import { advanceProgress, type Progress } from '@features/training/core/progress';
import { trainingOutput } from '@features/training/data/training';
import { useMountEffect } from '@platform/react/useMountEffect';
import { captureAccountScope } from '@platform/state/accountLifecycle';
import { ApiError, getApiErrorMessage } from '@platform/transport/http';
import { socketHub } from '@platform/transport/socketHub';
import { Button } from '@platform/ui/Button';
import { useMutation, useQuery } from '@tanstack/react-query';
import { useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';

export interface ApplyTraining {
  canApply: boolean;
  onApply: (key: string) => void;
}

const TrainedModel = ({ modelKey, canApply, onApply }: ApplyTraining & { modelKey: string }) => {
  const { t } = useTranslation();
  const model = useModelsSelector((snapshot) => snapshot.modelsByKey.get(modelKey));
  useMountEffect(() => {
    void refreshModels();
  });
  const apply = useCallback(() => onApply(modelKey), [onApply, modelKey]);
  const retry = useCallback(() => void refreshModels(), []);
  if (!model || model.is_missing) {
    return <Button onClick={retry}>{t('training.reload')}</Button>;
  }
  return (
    <Button colorPalette="accent" onClick={apply} unavailableReason={canApply ? undefined : t('training.selectBase')}>
      {t('training.apply')}
    </Button>
  );
};

const LossChart = ({ progress }: { progress: Progress }) => {
  const { t } = useTranslation();
  const { losses, step, total } = progress;
  const min = Math.min(...losses);
  const range = Math.max(...losses) - min;
  const points = losses
    .map((loss, i) => `${(i * 400) / Math.max(1, losses.length - 1)},${range ? 96 - ((loss - min) / range) * 92 : 50}`)
    .join(' ');
  return (
    <Stack>
      <HStack justify="space-between">
        <Text>{t('training.progress', { step, total })}</Text>
        <Text>
          {t('training.loss')} {losses.at(-1)}
        </Text>
      </HStack>
      <progress aria-label={t('training.steps')} max={total} value={step} style={PROGRESS_STYLE} />
      {losses.length > 1 ? (
        <Box bg="bg.subtle" rounded="md" p="2">
          <svg viewBox="0 0 400 100" role="img" aria-label={t('training.chart', { n: losses.length })}>
            <polyline fill="none" stroke="currentColor" strokeWidth="1.5" points={points} />
          </svg>
        </Box>
      ) : null}
      {progress.image ? (
        <Image alt={t('training.preview')} src={progress.image} maxH="18rem" objectFit="contain" />
      ) : null}
    </Stack>
  );
};
const PROGRESS_STYLE = { width: '100%' };

export const TrainingMonitor = ({
  job,
  onReset,
  ...apply
}: ApplyTraining & { job: UtilityJob; onReset: () => void }) => {
  const { t } = useTranslation();
  const [owner] = useState(captureAccountScope);
  const [progress, setProgress] = useState<Progress | null>(null);
  const { data, error, refetch } = useQuery({
    queryKey: ['training', owner.epoch, job.queueId, job.itemId, job.batchId],
    queryFn: ({ signal }) => readUtilityJob(job, AbortSignal.any([signal, owner.signal, AbortSignal.timeout(15000)])),
    retry: false,
    staleTime: ({ state }) => (isFinished(state.data?.status) ? Infinity : 0),
    refetchInterval: ({ state }) => (isFinished(state.data?.status) || isGone(state.error) ? false : 15000),
  });
  const cancel = useMutation({
    mutationFn: () => cancelUtilityJob(job, AbortSignal.any([owner.signal, AbortSignal.timeout(15000)])),
    onSuccess: () => void refetch(),
  });
  useMountEffect(() => {
    const matches = (event: InvocationProgressEvent | QueueItemStatusChangedEvent) =>
      event.queue_id === job.queueId && event.item_id === job.itemId && event.batch_id === job.batchId;
    const stopProgress = socketHub.on('invocation_progress', (event: InvocationProgressEvent) => {
      if (matches(event)) {
        setProgress((current) => advanceProgress(current, event.message, event.image?.dataURL));
      }
    });
    const stopStatus = socketHub.on('queue_item_status_changed', (event: QueueItemStatusChangedEvent) => {
      if (matches(event)) {
        void refetch();
      }
    });
    return () => {
      stopProgress();
      stopStatus();
    };
  });
  const finished = isFinished(data?.status) || isGone(error);
  const output = data?.status === 'completed' ? trainingOutput(data.outputs) : null;

  const { mutate } = cancel;
  const retry = useCallback(() => void refetch(), [refetch]);
  const requestCancel = useCallback(() => mutate(), [mutate]);

  return (
    <Stack gap="4" overflowWrap="anywhere">
      <HStack justify="space-between" wrap="wrap">
        <Text fontWeight="semibold">
          {job.queueId} · #{job.itemId}
        </Text>
        <Text role="status">
          {!data
            ? t('common.loading')
            : data.status === 'in_progress'
              ? t('training.running')
              : t(`common.status.${data.status}`)}
        </Text>
      </HStack>
      {progress ? <LossChart progress={progress} /> : null}
      {data?.error ? (
        <Text role="alert" color="fg.error">
          {data.error}
        </Text>
      ) : null}
      {error || cancel.error ? (
        <Text role="alert">{getApiErrorMessage(error ?? cancel.error, t('common.unknownError'))}</Text>
      ) : null}
      {error && !isGone(error) ? <Button onClick={retry}>{t('common.retry')}</Button> : null}
      {output ? <Text>{output.path}</Text> : null}
      {output?.modelKey ? <TrainedModel {...apply} modelKey={output.modelKey} /> : null}
      {finished ? (
        <Button onClick={onReset}>{t('training.new')}</Button>
      ) : (
        <Button
          colorPalette="red"
          variant="outline"
          loading={cancel.isPending}
          disabled={!data || cancel.isSuccess}
          onClick={requestCancel}
        >
          {t('training.cancel')}
        </Button>
      )}
    </Stack>
  );
};
const isFinished = (status?: string) => status === 'completed' || status === 'failed' || status === 'canceled';
const isGone = (error: unknown) => error instanceof ApiError && error.status === 404;
