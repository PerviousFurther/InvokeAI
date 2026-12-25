import type { GenerationModelCatalogItem } from '@features/generation/contracts';
import type { DetailerPass, GenerateControl, GenerateModelConfig } from '@features/generation/core/types';

import { createListCollection, HStack, Image, Input, Stack, Text } from '@chakra-ui/react';
import { useDndMonitor } from '@dnd-kit/core';
import { GalleryPickerPopover } from '@features/gallery/picker';
import { galleryImageUrls, isGalleryImageDragData, useGalleryImageDroppable } from '@features/gallery/utility';
import { hasLayerDiffusionAdapter, isRunnableDetailerModel } from '@features/generation/core/baseGenerationPolicies';
import {
  CONTROL_ADAPTER_KINDS,
  createControlValidationSequence,
  getControlAdapterMinWeight,
  isControlKindSupportedForBase,
  isControlModelUsableForKind,
} from '@features/generation/core/canvas/controlValidation';
import { getActiveRefiner } from '@features/generation/core/sdxlRefiner';
import {
  CONTROL_PRIORITY_MODES,
  resolveDetailerExternalModel,
  toDetailerExternalModel,
} from '@features/generation/core/settings';
import { runUtilityGraph } from '@features/queue/utility';
import { createUuid } from '@platform/browser/randomUuid';
import { useMountEffect } from '@platform/react/useMountEffect';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { useExternalStoreSelector } from '@platform/state/selectors';
import { socketHub } from '@platform/transport/socketHub';
import { Button } from '@platform/ui/Button';
import { Field } from '@platform/ui/Field';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { Select } from '@platform/ui/Select';
import { useRef, useCallback, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { GenerateDraft, GenerateSettingsUpdate } from './generateDebounce';

import { pickGenerateSettings } from './generateDebounce';
import { GenerationModelSelect, useGenerationUi } from './GenerationUiContext';
import { GenerateToggleSwitch } from './shared/GenerateToggleSwitch';

type Props = {
  draft: GenerateDraft;
  model: GenerateModelConfig;
  onCommit: (update: GenerateSettingsUpdate) => void;
  section: 'controls' | 'detail';
};
const NO_CONTROLS: GenerateControl[] = [];
const NO_PASSES: DetailerPass[] = [];
const IMAGE_ONLY = ['image'] as const;
const MAIN_TYPES = ['main'];
const CONTROL_TYPES = ['controlnet', 'control_lora', 't2i_adapter'];
const selectSettings = pickGenerateSettings([
  'adetailer',
  'layerDiffusionEnabled',
  'pidMode',
  'refinerModel',
  'refinerStart',
  'loras',
]);

const controlModel = (main: GenerateModelConfig, adapter: GenerationModelCatalogItem) => {
  if (adapter.base !== main.base || adapter.is_missing) {
    return null;
  }
  const channels = typeof adapter.cond_in_channels === 'number' ? adapter.cond_in_channels : null;
  const kind = CONTROL_ADAPTER_KINDS.find(
    (candidate) =>
      isControlKindSupportedForBase(main.base, candidate) &&
      isControlModelUsableForKind({ ...adapter, cond_in_channels: channels }, candidate)
  );
  if (!kind) {
    return null;
  }
  const { key, name, type, base, hash } = adapter;
  const modelControlArchitecture =
    adapter.control_architecture === 'instantx_union' || adapter.control_architecture === 'fun_union'
      ? adapter.control_architecture
      : null;
  return {
    kind,
    model: { base, key, name, type, hash },
    modelCondInChannels: channels,
    modelControlArchitecture,
  } as const;
};

const ControlMap = ({
  control,
  patch,
}: {
  control: GenerateControl;
  patch: (update: Partial<GenerateControl>) => void;
}) => {
  const { t } = useTranslation();
  const { notifications } = useGenerationUi();
  const [original, setOriginal] = useState(false);
  const [pending, setPending] = useState(false);
  const job = useRef<AbortController | null>(null);
  useMountEffect(() => () => job.current?.abort());
  const source = control.original?.imageName ?? control.imageName;
  const { showOriginal, useOriginal, canny, depth, cancel } = useMemo(() => {
    const run = async (type: string) => {
      const scope = captureAccountScope();
      const controller = new AbortController();
      job.current = controller;
      setPending(true);
      try {
        const graph = {
          id: createUuid(),
          edges: [],
          nodes: {
            control: { id: 'control', type, image: { image_name: source }, is_intermediate: false, use_cache: true },
          },
        };
        const { imageName } = await runUtilityGraph({ graph, hub: socketHub, signal: controller.signal });
        if (!controller.signal.aborted && isAccountScopeCurrent(scope)) {
          patch({ original: { imageName: source }, imageName });
          setOriginal(false);
        }
      } catch (error) {
        if (!controller.signal.aborted && isAccountScopeCurrent(scope)) {
          notifications.error(t('widgets.generate.controlFailed'), error instanceof Error ? error.message : undefined);
        }
      } finally {
        if (!controller.signal.aborted) {
          setPending(false);
        }
      }
    };
    const showOriginal = () => setOriginal(!original);
    const useOriginal = () => patch({ imageName: source, original: undefined });
    const canny = () => void run('canny_edge_detection');
    const depth = () => void run('depth_anything_depth_estimation');
    const cancel = () => {
      job.current?.abort();
      setPending(false);
    };
    return { showOriginal, useOriginal, canny, depth, cancel };
  }, [source, patch, notifications, t, original]);
  return (
    <HStack align="start">
      <Image
        boxSize="16"
        rounded="md"
        objectFit="contain"
        src={galleryImageUrls.thumbnail(original ? source : control.imageName)}
        alt={original ? source : control.imageName}
      />
      <HStack flexWrap="wrap">
        {pending ? (
          <Button onClick={cancel}>{t('widgets.generate.mapCancel')}</Button>
        ) : (
          <>
            <Button onClick={canny}>Canny</Button>
            <Button onClick={depth}>{t('widgets.generate.depthMap')}</Button>
          </>
        )}
        {control.original?.imageName && (
          <>
            <Button variant="ghost" onClick={showOriginal}>
              {original ? t('widgets.generate.showMap') : t('widgets.generate.showOriginal')}
            </Button>
            <Button variant="ghost" disabled={pending} onClick={useOriginal}>
              {t('widgets.generate.useOriginal')}
            </Button>
          </>
        )}
      </HStack>
    </HStack>
  );
};

const Controls = ({ draft, model, onCommit }: Props) => {
  const { t } = useTranslation();
  const { models } = useGenerationUi();
  const controls = useExternalStoreSelector(draft.subscribe, draft.getSnapshot, (s) => s.controls) ?? NO_CONTROLS;
  const valid = useCallback((item: GenerationModelCatalogItem) => Boolean(controlModel(model, item)), [model]);
  const adapter = models.catalog.find(valid);
  const add = useCallback(
    (imageName: string) => {
      const choice = adapter && controlModel(model, adapter);
      if (!choice) {
        return;
      }
      const id = createUuid();
      onCommit((current) => {
        const list = current.controls ?? [];
        return list.length >= 12
          ? current
          : {
              ...current,
              controls: [
                ...list,
                { ...choice, id, imageName, weight: 1, isEnabled: true, controlMode: null, beginEndStepPct: [0, 1] },
              ],
            };
      });
    },
    [model, onCommit, adapter]
  );
  const disabled = !adapter || controls.length >= 12;
  const { setNodeRef, isOver } = useGalleryImageDroppable({ id: 'generate-control', disabled });
  useDndMonitor({
    onDragEnd: (event) => {
      const data = event.active.data.current;
      if (event.over?.id === 'generate-control' && isGalleryImageDragData(data)) {
        for (const item of data.items.slice(0, 12 - controls.length)) {
          add(item.name);
        }
      }
    },
  });
  const { open, pick } = useMemo(() => {
    const open = () => models.openManager({ modelType: 'controlnet' });
    const pick = (item: { kind: string; name: string }) => {
      if (item.kind === 'image') {
        add(item.name);
      }
    };
    return { open, pick };
  }, [models, add]);
  const priorities = createListCollection({
    items: CONTROL_PRIORITY_MODES.map((value) => ({
      value,
      label: t(`widgets.layers.control.priorityModes.${value}`),
    })),
  });
  const controlHandlers = useMemo(
    () =>
      controls.map((control) => {
        const patch = (update: Partial<GenerateControl>) =>
          onCommit((current) => ({
            ...current,
            controls: current.controls?.map((row) => (row.id === control.id ? { ...row, ...update } : row)),
          }));
        const remove = () =>
          onCommit((current) => ({ ...current, controls: current.controls?.filter((row) => row.id !== control.id) }));
        const changeModel = (item: GenerationModelCatalogItem | null) => {
          const choice = item && controlModel(model, item);
          if (choice) {
            patch({ ...choice, weight: Math.max(control.weight, getControlAdapterMinWeight(choice.kind)) });
          }
        };
        const [start, end] = control.beginEndStepPct;
        const weight = (value: number) => patch({ weight: value });
        const begin = (value: number) => patch({ beginEndStepPct: [value, end] });
        const finish = (value: number) => patch({ beginEndStepPct: [start, value] });
        const toggle = (isEnabled: boolean) => patch({ isEnabled });
        const selection = [control.controlMode ?? 'balanced'];
        const priority = ({ value: [value] }: { value: string[] }) =>
          patch({ controlMode: CONTROL_PRIORITY_MODES.find((mode) => mode === value) ?? null });
        return { patch, remove, changeModel, start, end, weight, begin, finish, toggle, selection, priority };
      }),
    [controls, model, onCommit]
  );
  const validate = createControlValidationSequence(model);
  return (
    <Stack gap="3" ref={setNodeRef} bg={isOver ? 'bg.emphasized' : undefined}>
      {controls.map((control, index) => {
        const { patch, remove, changeModel, start, end, weight, begin, finish, toggle, selection, priority } =
          controlHandlers[index]!;
        const issue = control.isEnabled
          ? validate({
              ...control,
              adapterModel: models.catalog.some((m) => m.key === control.model.key && !m.is_missing)
                ? { ...control.model, cond_in_channels: control.modelCondInChannels }
                : null,
            })
          : null;
        return (
          <Stack key={control.id}>
            <GenerateToggleSwitch label={control.model.name} checked={control.isEnabled} onCheckedChange={toggle} />
            <GenerationModelSelect
              value={control.model.key}
              filter={valid}
              modelTypes={CONTROL_TYPES}
              onChange={changeModel}
            />
            {issue && (
              <Text color="fg.error" fontSize="sm">
                {t(`widgets.layers.control.validation.${issue}`)}
              </Text>
            )}
            {control.kind === 'controlnet' && model.base !== 'flux' && (
              <Select
                aria-label={t('widgets.layers.control.rows.priority')}
                collection={priorities}
                value={selection}
                onValueChange={priority}
              />
            )}
            <ControlMap key={control.imageName} control={control} patch={patch} />
            <ScrubberField
              label={t('widgets.generate.controlWeight')}
              value={control.weight}
              min={getControlAdapterMinWeight(control.kind)}
              max={2}
              step={0.05}
              onChange={weight}
            />
            {control.kind !== 'control_lora' && (
              <>
                <ScrubberField
                  label={t('widgets.generate.controlStart')}
                  value={start}
                  min={0}
                  max={end - 0.01}
                  step={0.01}
                  onChange={begin}
                />
                <ScrubberField
                  label={t('widgets.generate.controlEnd')}
                  value={end}
                  min={start + 0.01}
                  max={1}
                  step={0.01}
                  onChange={finish}
                />
              </>
            )}
            <Button variant="ghost" onClick={remove}>
              {t('widgets.generate.removeControl')}
            </Button>
          </Stack>
        );
      })}
      {adapter ? (
        <GalleryPickerPopover accept={IMAGE_ONLY} label={t('widgets.generate.addControl')} onPick={pick}>
          <Button disabled={disabled} variant="outline">
            {t('widgets.generate.addControl')}
          </Button>
        </GalleryPickerPopover>
      ) : (
        <Button onClick={open}>{t('widgets.generate.installControl')}</Button>
      )}
      <Text color="fg.muted" fontSize="sm">
        {t('widgets.generate.mapHint')}
      </Text>
    </Stack>
  );
};

/** A pass's own model; empty runs the pass on the main model, a pick loads a second model for it. */
const DetailModel = ({
  index,
  main,
  model,
  onChange,
}: {
  index: number;
  main: GenerateModelConfig;
  model: DetailerPass['externalModel'];
  onChange: (item: GenerationModelCatalogItem | null) => void;
}) => {
  const { t } = useTranslation();
  const { models } = useGenerationUi();
  const useNative = useCallback(() => onChange(null), [onChange]);
  // Picking the main model would only reload it at its defaults.
  const isPickable = useCallback(
    (item: GenerationModelCatalogItem) => item.key !== main.key && isRunnableDetailerModel(item),
    [main.key]
  );
  const installed = useMemo(
    () => model && resolveDetailerExternalModel(model, models.catalog),
    [model, models.catalog]
  );
  const missing = model && models.status === 'loaded' && !installed;
  const label = `ADetailer ${index + 1} · ${t('widgets.generate.model')}`;
  const nativeButton = useMemo(
    () =>
      model ? (
        <Button size="xs" variant="ghost" onClick={useNative}>
          {t('widgets.generate.detailNative')}
        </Button>
      ) : null,
    [model, t, useNative]
  );
  return (
    <Field
      label={label}
      error={missing ? t('widgets.generate.issues.detailerModel') : null}
      {...(model ? { helpText: t('widgets.generate.detailModelCost') } : {})}
      labelEnd={nativeButton}
    >
      <GenerationModelSelect
        modelTypes={MAIN_TYPES}
        filter={isPickable}
        value={installed?.key ?? null}
        placeholder={model?.name ?? main.name}
        emptyLabel={model?.name ?? main.name}
        scopeLabel={t('widgets.generate.detailModelScope')}
        onChange={onChange}
      />
    </Field>
  );
};

const Detail = ({ draft, model, onCommit }: Props) => {
  const { t } = useTranslation();
  const settings = useExternalStoreSelector(draft.subscribe, draft.getSnapshot, selectSettings);
  const passes = settings.adetailer ?? NO_PASSES;
  const add = useCallback(
    () =>
      onCommit({
        adetailer: [
          ...passes,
          {
            isEnabled: true,
            detector: passes.length ? 'hand' : 'face',
            target: 'face',
            detailPrompt: '',
            padding: 32,
            resolution: model.base === 'sd-1' ? 512 : 1024,
            confidence: 0.3,
            strength: 0.4,
            maxDetections: 2,
          },
        ],
      }),
    [passes, model.base, onCommit]
  );
  const passHandlers = useMemo(
    () =>
      passes.map((pass, index) => {
        const patch = (change: Partial<DetailerPass>) =>
          onCommit((current) => ({
            ...current,
            adetailer: current.adetailer?.map((row, i) => (i === index ? { ...row, ...change } : row)),
          }));
        const remove = () => onCommit({ adetailer: passes.filter((_, i) => index !== i) });
        const enabled = (isEnabled: boolean) => patch({ isEnabled });
        const changeModel = (item: GenerationModelCatalogItem | null) => {
          if (item === null || isRunnableDetailerModel(item)) {
            patch({ externalModel: item ? toDetailerExternalModel(item) : undefined });
          }
        };
        const target = (event: React.ChangeEvent<HTMLInputElement>) => patch({ target: event.target.value });
        const prompt = (event: React.ChangeEvent<HTMLInputElement>) => patch({ detailPrompt: event.target.value });
        const detector = ({ value: [value] }: { value: string[] }) => {
          if (value === 'hand' || value === 'face' || value === 'grounding_dino') {
            patch({ detector: value });
          }
        };
        const size = ({ value: [value] }: { value: string[] }) =>
          patch({ resolution: value === '1024' ? 1024 : value === '512' ? 512 : 768 });
        const selection = [pass.detector];
        const resolution = [String(pass.resolution)];
        const number = (key: 'confidence' | 'strength' | 'padding' | 'maxDetections') => (value: number) =>
          patch({ [key]: value });
        return {
          patch: {
            confidence: number('confidence'),
            strength: number('strength'),
            padding: number('padding'),
            maxDetections: number('maxDetections'),
          },
          remove,
          enabled,
          target,
          changeModel,
          prompt,
          detector,
          size,
          selection,
          resolution,
        };
      }),
    [passes, onCommit]
  );
  const detectors = createListCollection({
    items: [
      { value: 'face', label: t('widgets.generate.detectFace') },
      { value: 'hand', label: t('widgets.generate.detectHand') },
      { value: 'grounding_dino', label: 'Grounding DINO + SAM 2' },
    ],
  });
  const sizes = createListCollection({
    items: ['512', '768', '1024'].map((value) => ({ value, label: `${value} px` })),
  });
  const toggleLayer = useCallback((layerDiffusionEnabled: boolean) => onCommit({ layerDiffusionEnabled }), [onCommit]);
  const blocked =
    !hasLayerDiffusionAdapter(settings) || settings.pidMode !== 'off' || Boolean(getActiveRefiner(settings, model));
  const transparent = model.base === 'sdxl' && settings.layerDiffusionEnabled === true;
  return (
    <Stack gap="3">
      {model.base === 'sdxl' && (
        <GenerateToggleSwitch
          label="Layer Diffusion · RGBA"
          helpText={t('widgets.generate.layerHelp')}
          checked={transparent}
          disabled={blocked && !transparent}
          onCheckedChange={toggleLayer}
        />
      )}
      {!transparent && (
        <>
          {passes.map((pass, index) => {
            const { patch, remove, enabled, target, changeModel, prompt, detector, size, selection, resolution } =
              passHandlers[index]!;
            const numberField = (
              key: 'confidence' | 'strength' | 'padding' | 'maxDetections',
              label: string,
              min: number,
              max: number,
              step: number
            ) => {
              const change = patch[key];
              return (
                <ScrubberField label={label} value={pass[key]} min={min} max={max} step={step} onChange={change} />
              );
            };

            return (
              <Stack key={index}>
                <GenerateToggleSwitch
                  label={`ADetailer ${index + 1}`}
                  checked={pass.isEnabled}
                  onCheckedChange={enabled}
                />
                <Select
                  aria-label={t('widgets.generate.detector')}
                  collection={detectors}
                  value={selection}
                  onValueChange={detector}
                />
                {pass.detector === 'grounding_dino' && (
                  <Input
                    aria-label={t('widgets.generate.detectTarget')}
                    maxLength={256}
                    placeholder={t('widgets.generate.detectTarget')}
                    value={pass.target}
                    onChange={target}
                  />
                )}
                <Input
                  aria-label={t('widgets.generate.detailPrompt')}
                  maxLength={4096}
                  placeholder={t('widgets.generate.detailPrompt')}
                  value={pass.detailPrompt}
                  onChange={prompt}
                />
                <Select
                  aria-label={t('widgets.generate.detailResolution')}
                  collection={sizes}
                  value={resolution}
                  onValueChange={size}
                />
                {numberField('confidence', t('widgets.generate.detailConfidence'), 0.01, 1, 0.01)}
                {numberField('strength', t('widgets.generate.detailStrength'), 0.01, 1, 0.01)}
                {numberField('padding', t('widgets.generate.detailPadding'), 0, 256, 1)}
                {numberField('maxDetections', t('widgets.generate.detailLimit'), 1, 4, 1)}
                <DetailModel index={index} main={model} model={pass.externalModel} onChange={changeModel} />
                <Button variant="ghost" onClick={remove}>
                  {t('widgets.generate.removeDetail')}
                </Button>
              </Stack>
            );
          })}
          <Button variant="outline" disabled={passes.length >= 3} onClick={add}>
            {t('widgets.generate.addDetail')}
          </Button>
        </>
      )}
    </Stack>
  );
};
export default function GenerateExtras(props: Props) {
  return props.section === 'controls' ? <Controls {...props} /> : <Detail {...props} />;
}
