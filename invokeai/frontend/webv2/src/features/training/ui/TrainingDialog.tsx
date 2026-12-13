import type { FormEvent } from 'react';

import { Box, chakra, HStack, Input, NativeSelect, Portal, SimpleGrid, Stack, Text, Textarea } from '@chakra-ui/react';
import { galleryBoardsOptions } from '@features/gallery/queries';
import { galleryImageUrls } from '@features/gallery/utility';
import { ensureModelsLoaded, refreshModels, useModelsSelector } from '@features/models';
import { readRecovery, saveRecovery, RecoveryUnavailable } from '@features/training/data/recovery';
import {
  trainingChoices,
  canReplay,
  enqueueTraining,
  prepareTraining,
  previewDataset,
  type Dataset,
} from '@features/training/data/training';
import { createUuid } from '@platform/browser/randomUuid';
import { useMountEffect } from '@platform/react/useMountEffect';
import { captureAccountScope } from '@platform/state/accountLifecycle';
import { ApiError, getApiErrorMessage } from '@platform/transport/http';
import { Button, CloseButton } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { Field } from '@platform/ui/Field';
import { useMutation, useQuery } from '@tanstack/react-query';
import { useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { TrainingMonitor, type ApplyTraining } from './TrainingMonitor';

const COLUMNS = { base: 1, md: 2 };
const PARAMS = { base: 2, sm: 3 };
const numeric = [
  ['steps', 500, 1, 100000, 1],
  ['resolution', 1024, 256, 4096, 64],
  ['lr', 0.0001, 0, 1, 'any'],
  ['rank', 16, 1, 256, 1],
  ['alpha', 16, 0, 512, 'any'],
  ['seed', 42, 0, Number.MAX_SAFE_INTEGER, 1],
  ['batch', 1, 1, 64, 1],
  ['accumulation', 1, 1, 128, 1],
  ['repeats', 1, 1, 100, 1],
] as const;
const TrainingFields = () => {
  const { t } = useTranslation();
  const catalog = useModelsSelector((snapshot) => snapshot.models);
  const status = useModelsSelector((snapshot) => snapshot.status);
  const bases = catalog.filter(
    (model) =>
      model.type === 'main' &&
      model.base === 'sdxl' &&
      (!model.variant || model.variant === 'normal') &&
      model.format === 'diffusers' &&
      !model.is_missing
  );
  useMountEffect(() => {
    void ensureModelsLoaded();
  });
  const refresh = useCallback(() => void refreshModels(), []);
  return (
    <Stack gap="3" minW="0">
      <Text fontWeight="semibold" fontSize="lg">
        {t('training.settings')}
      </Text>
      <Field label={t('training.model')} required>
        <NativeSelect.Root>
          <NativeSelect.Field name="model">
            <option value="">{t('training.choose')}</option>
            {bases.map((base) => (
              <option key={base.key} value={base.key}>
                {base.name}
              </option>
            ))}
          </NativeSelect.Field>
          <NativeSelect.Indicator />
        </NativeSelect.Root>
      </Field>
      {!bases.length ? (
        <HStack>
          <Text color="fg.muted">{status === 'loading' ? t('common.loading') : t('training.empty')}</Text>
          <Button type="button" onClick={refresh}>
            {t('common.refresh')}
          </Button>
        </HStack>
      ) : null}
      <SimpleGrid columns={2} gap="3">
        <Field label={t('training.name')} required>
          <Input name="name" required maxLength={128} />
        </Field>
        <Field label={t('training.queue')}>
          <Input name="queue" maxLength={255} placeholder={t('training.defaultQueue')} />
        </Field>
      </SimpleGrid>
      <chakra.label display="flex" gap="2" alignItems="center">
        <input name="install" type="checkbox" defaultChecked />
        {t('training.install')}
      </chakra.label>
      <SimpleGrid columns={PARAMS} gap="3">
        {numeric.map(([key, value, min, max, step]) => (
          <Field key={key} label={t(`training.${key}`)}>
            <Input name={key} type="number" defaultValue={value} min={min} max={max} step={step} required />
          </Field>
        ))}
      </SimpleGrid>
      <details>
        <chakra.summary cursor="pointer" fontWeight="semibold">
          {t('training.advanced')}
        </chakra.summary>
        <Stack gap="3" pt="3">
          <SimpleGrid columns={PARAMS} gap="3">
            {Object.entries(trainingChoices).map(([key, options]) => (
              <Field key={key} label={t(`training.${key}`)}>
                <NativeSelect.Root>
                  <NativeSelect.Field name={key}>
                    {options.map((option) => (
                      <option key={option} value={option}>
                        {option}
                      </option>
                    ))}
                  </NativeSelect.Field>
                  <NativeSelect.Indicator />
                </NativeSelect.Root>
              </Field>
            ))}
          </SimpleGrid>
          <SimpleGrid columns={2} gap="3">
            {['save', 'sample'].map((key) => (
              <Field key={key} label={t(`training.${key}`)}>
                <Input type="number" name={key} min={1} placeholder={t('training.off')} />
              </Field>
            ))}
          </SimpleGrid>
          <Field label={t('training.prompts')}>
            <Textarea name="prompts" rows={2} />
          </Field>
        </Stack>
      </details>
    </Stack>
  );
};

const PAGE_SIZE = 8;

export const TrainingDialog = ({
  open,
  onClose,
  returnFocus,
  ...apply
}: ApplyTraining & { open: boolean; onClose: () => void; returnFocus: () => HTMLElement | null }) => {
  const { t } = useTranslation();
  const [scope] = useState(captureAccountScope);
  const [formId] = useState(createUuid);
  const [source, setSource] = useState('board');
  const [location, setLocation] = useState('');
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [overrides, setOverrides] = useState<Record<string, string>>({});
  const [page, setPage] = useState(0);
  const boards = useQuery({ ...galleryBoardsOptions(), enabled: open && source === 'board' });
  const preview = useQuery({
    queryKey: ['training-dataset', scope.epoch, dataset],
    queryFn: ({ signal }) => previewDataset(dataset!, signal),
    enabled: Boolean(dataset),
    gcTime: 0,
    staleTime: Infinity,
    retry: false,
  });
  const samples = preview.data?.samples ?? [];

  const [restored, setRestored] = useState(() => {
    try {
      return readRecovery(scope);
    } catch {
      return new RecoveryUnavailable();
    }
  });
  const submit = useMutation({
    mutationFn: enqueueTraining,
    retry: (failure, error) => failure < 2 && canReplay(error),
    onError: (error) => {
      if (error instanceof ApiError && !canReplay(error)) {
        setRestored(null);
      }
    },
  });
  const job = submit.data ?? (restored && 'job' in restored ? restored.job : null);
  const unavailable = restored instanceof RecoveryUnavailable || submit.error instanceof RecoveryUnavailable;
  const pending = restored && 'body' in restored ? restored : null;
  const uncertain = !!pending || (!!submit.error && canReplay(submit.error));
  const { mutate, variables, isPending } = submit;
  const { reset } = submit;
  const resetJob = useCallback(() => {
    try {
      saveRecovery(scope, null);
      setRestored(null);
      reset();
    } catch {
      setRestored(new RecoveryUnavailable());
    }
  }, [reset, scope]);
  const clearDataset = useCallback(() => {
    setDataset(null);
    setOverrides({});
    setPage(0);
  }, []);
  const changeSource = useCallback(
    (event: React.ChangeEvent<HTMLSelectElement>) => {
      clearDataset();
      setSource(event.target.value);
      setLocation('');
    },
    [clearDataset]
  );
  const changeLocation = useCallback(
    (event: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
      clearDataset();
      setLocation(event.target.value);
    },
    [clearDataset]
  );
  const { refetch: reload } = preview;
  const inspect = useCallback(() => {
    if (dataset) {
      setPage(0);
      setOverrides({});
      void reload();
    } else {
      setDataset(
        source === 'board'
          ? { source_type: 'board', board_id: location }
          : { source_type: 'directory', directory: location.trim() }
      );
    }
  }, [dataset, reload, source, location]);
  const submitForm = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      if (isPending || job) {
        return;
      }
      if (pending) {
        mutate({ ...pending, owner: scope });
        return;
      }
      if (!dataset || !samples.length || !preview.data || preview.isFetching || preview.error) {
        return;
      }
      mutate(
        uncertain && variables
          ? variables
          : prepareTraining(new FormData(event.currentTarget), dataset, preview.data, overrides)
      );
    },
    [
      isPending,
      dataset,
      samples.length,
      mutate,
      uncertain,
      variables,
      overrides,
      pending,
      scope,
      job,
      preview.data,
      preview.isFetching,
      preview.error,
    ]
  );
  const editCaption = useCallback((event: React.ChangeEvent<HTMLInputElement>) => {
    const { name, value } = event.currentTarget;
    setOverrides((previous) => ({ ...previous, [name]: value }));
  }, []);
  const { refetch: loadBoards } = boards;
  const retryBoards = useCallback(() => void loadBoards(), [loadBoards]);
  const next = useCallback(() => setPage((value) => value + 1), []);
  const prev = useCallback(() => setPage((value) => value - 1), []);
  const close = useCallback(
    ({ open }: Dialog.OpenChangeDetails) => {
      if (!open) {
        onClose();
      }
    },
    [onClose]
  );
  const busy = submit.isPending || uncertain;
  return (
    <Dialog.Root
      open={open}
      onOpenChange={close}
      finalFocusEl={returnFocus}
      unmountOnExit={false}
      scrollBehavior="inside"
    >
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content maxW={job || pending ? '34rem' : '60rem'} w="calc(100% - 2rem)">
            <Dialog.Header>
              <Dialog.Title>{t('training.title')}</Dialog.Title>
              <Dialog.CloseTrigger asChild>
                <CloseButton type="button" />
              </Dialog.CloseTrigger>
            </Dialog.Header>
            <Dialog.Body>
              {job ? <TrainingMonitor job={job} onReset={resetJob} {...apply} /> : null}
              <form id={formId} onSubmit={submitForm} hidden={!!job || !!pending}>
                <fieldset disabled={busy}>
                  <SimpleGrid columns={COLUMNS} gap="6">
                    <Stack minW="0" gap="3">
                      <Text fontWeight="semibold" fontSize="lg">
                        {t('training.dataset')}
                      </Text>
                      <Field label={t('training.source')}>
                        <NativeSelect.Root>
                          <NativeSelect.Field value={source} onChange={changeSource}>
                            <option value="board">{t('training.board')}</option>
                            <option value="directory">{t('training.directory')}</option>
                          </NativeSelect.Field>
                          <NativeSelect.Indicator />
                        </NativeSelect.Root>
                      </Field>
                      {source === 'board' ? (
                        <Field label={t('training.board')}>
                          <NativeSelect.Root>
                            <NativeSelect.Field value={location} onChange={changeLocation}>
                              <option value="">{boards.isPending ? t('common.loading') : t('training.choose')}</option>
                              {boards.data
                                ?.filter((board) => board.kind === 'board')
                                .map((board) => (
                                  <option key={board.id} value={board.id}>
                                    {board.name} ({board.imageCount})
                                  </option>
                                ))}
                            </NativeSelect.Field>
                            <NativeSelect.Indicator />
                          </NativeSelect.Root>
                        </Field>
                      ) : (
                        <Field label={t('training.folder')} helpText={t('training.folderHelp')}>
                          <Input value={location} onChange={changeLocation} />
                        </Field>
                      )}
                      {source === 'board' &&
                      (boards.isError || boards.data?.every((board) => board.kind !== 'board')) ? (
                        <HStack>
                          <Text>{boards.isError ? t('common.somethingWentWrong') : t('training.noBoards')}</Text>
                          <Button type="button" onClick={retryBoards}>
                            {t('common.retry')}
                          </Button>
                        </HStack>
                      ) : null}
                      <Field label={t('training.trigger')}>
                        <Input name="trigger" />
                      </Field>
                      <Field label={t('training.caption')}>
                        <Input name="caption" />
                      </Field>
                      <Button type="button" onClick={inspect} loading={preview.isFetching} disabled={!location.trim()}>
                        {samples.length ? t('training.refresh') : t('training.inspect')}
                      </Button>
                      {preview.error ? (
                        <Text role="alert">{getApiErrorMessage(preview.error, t('common.unknownError'))}</Text>
                      ) : null}
                      {preview.data && !samples.length ? <Text role="status">{t('training.noSamples')}</Text> : null}
                      {samples.length ? (
                        <HStack justify="space-between">
                          <Text>{t('training.images', { n: samples.length })}</Text>
                          <Button type="button" disabled={!page} onClick={prev}>
                            {t('training.prev')}
                          </Button>
                          <Button type="button" disabled={(page + 1) * PAGE_SIZE >= samples.length} onClick={next}>
                            {t('training.next')}
                          </Button>
                        </HStack>
                      ) : null}
                      {samples.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE).map((sample) => (
                        <HStack key={sample.name}>
                          {source === 'board' ? (
                            <chakra.img
                              boxSize="10"
                              rounded="sm"
                              objectFit="cover"
                              alt=""
                              src={galleryImageUrls.thumbnail(sample.name)}
                            />
                          ) : null}
                          <Box minW="0" flex="1">
                            <Text truncate color="fg.muted">
                              {sample.name}
                            </Text>
                            <Input
                              aria-label={sample.name}
                              name={sample.name}
                              onChange={editCaption}
                              value={Object.hasOwn(overrides, sample.name) ? overrides[sample.name] : sample.caption}
                            />
                          </Box>
                        </HStack>
                      ))}
                    </Stack>
                    <TrainingFields />
                  </SimpleGrid>
                </fieldset>
              </form>
            </Dialog.Body>
            <Dialog.Footer flexWrap="wrap">
              {!job && (submit.error || pending || unavailable) ? (
                <Text role="alert" flex="1" color="fg.error" overflowWrap="anywhere">
                  {unavailable
                    ? t('training.storage')
                    : uncertain
                      ? t('training.uncertain')
                      : getApiErrorMessage(submit.error, t('common.unknownError'))}
                </Text>
              ) : null}
              <Button type="button" variant="outline" onClick={onClose}>
                {t('common.close')}
              </Button>
              {!job ? (
                <Button
                  type="submit"
                  form={formId}
                  colorPalette="accent"
                  disabled={!pending && (!samples.length || !!preview.error || preview.isFetching)}
                  loading={submit.isPending}
                >
                  {uncertain ? t('common.retry') : t('training.start')}
                </Button>
              ) : null}
            </Dialog.Footer>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};
