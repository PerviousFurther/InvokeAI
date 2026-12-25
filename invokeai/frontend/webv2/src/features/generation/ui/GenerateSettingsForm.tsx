import type { GenerationModelCatalogItem as ModelConfig } from '@features/generation/contracts';
import type { GenerationIssue, GenerationIssueFix } from '@features/generation/core/generationIssues';
import type { GenerateModelConfig, GenerateSettings, LoraModelConfig } from '@features/generation/core/types';
import type { ComponentProps } from 'react';

import { Stack, Skeleton } from '@chakra-ui/react';
import { getGenerateInvocationIssues } from '@features/generation/core/baseGenerationPolicies';
import {
  getSuggestedControlKind,
  isControlKindSupportedForBase,
} from '@features/generation/core/canvas/controlValidation';
import { isDetailerModel } from '@features/generation/core/detailerSupport';
import { getGenerationIssueFixPatch } from '@features/generation/core/generationIssues';
import { createExternalStoreCore } from '@platform/state/externalStoreCore';
import { useExternalStoreSelector } from '@platform/state/selectors';
import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { GenerateAdvancedFields } from './GenerateAdvancedFields';
import { GenerateCanvasSections } from './GenerateCanvasSections';
import { GenerateComponentsSection } from './GenerateComponentsSection';
import {
  applyGenerateSettingsPatch,
  applyGenerateSettingsUpdate,
  getChangedGenerateSettingsPatch,
  type GenerateSettingsUpdate,
  mergeGenerateSettingsUpdate,
  type PendingGenerateSettingsUpdate,
  reuseEqualGenerateSettingsValues,
} from './generateDebounce';
import { GenerateDimensionFields } from './GenerateDimensionFields';
import { useRegisterGenerateDraftFlusher } from './generateDraftRegistry';
import { getSettingsWithLatestPromptFields } from './generateFormViewModel';
import { GenerateGuidanceSection } from './GenerateGuidanceSection';
import { GenerateModelCard } from './GenerateModelCard';
import { GenerateProviderOptionsSection } from './GenerateProviderOptionsSection';
import { GenerateRefinerSection } from './GenerateRefinerSection';
import { GenerateRenderSection } from './GenerateRenderSection';
import { useGenerationUi } from './GenerationUiContext';
import { GeneratePromptFields } from './promptFields';
import { GenerateCollapsibleSection } from './shared/GenerateCollapsibleSection';
import { areGenerationIssuesEqual, GenerateIssuesProvider } from './shared/GenerateIssues';

const GenerateExtras = lazy(() => import('./GenerateExtras'));
const EXTRAS_FALLBACK = <Skeleton h="9" />;
const GENERATE_INPUT_DEBOUNCE_MS = 250;
const NO_ISSUES: readonly GenerationIssue[] = [];

const GenerateExtraSection = ({
  projectId,
  ...props
}: ComponentProps<typeof GenerateExtras> & { projectId: string }) => {
  const { draft, model, section } = props;
  const { t } = useTranslation();
  const isControls = section === 'controls';
  const { controls, passes, transparent } = useExternalStoreSelector(
    draft.subscribe,
    draft.getSnapshot,
    (settings) => ({
      controls: isControls ? settings.controls : undefined,
      passes: isControls ? undefined : settings.adetailer,
      transparent: !isControls && model.base === 'sdxl' && settings.layerDiffusionEnabled === true,
    })
  );
  const total = controls?.length ?? passes?.length ?? 0;
  const active = controls
    ? controls.filter(
        (control) =>
          control.isEnabled &&
          control.model.base === model.base &&
          isControlKindSupportedForBase(model.base, control.kind)
      ).length
    : (passes?.filter((pass) => pass.isEnabled).length ?? 0);
  const summary = useMemo(() => {
    if (transparent) {
      return ['RGBA'];
    }
    if (!total) {
      return undefined;
    }
    return [
      active === total
        ? t('widgets.generate.activeCount', { count: active })
        : t('widgets.generate.activeOfTotal', { active, total }),
    ];
  }, [active, t, total, transparent]);

  return (
    <GenerateCollapsibleSection
      label={isControls ? 'ControlNet' : model.base === 'sdxl' ? 'ADetailer · Layer Diffusion' : 'ADetailer'}
      sectionId={isControls ? 'generateControls' : 'generateDetail'}
      lazyMount
      isChanged={active > 0 || transparent}
      summary={summary}
    >
      <Suspense fallback={EXTRAS_FALLBACK}>
        <GenerateExtras key={projectId} {...props} />
      </Suspense>
    </GenerateCollapsibleSection>
  );
};

interface GenerateSettingsFormProps {
  isLoadingModels: boolean;
  loadError: string | null;
  settings: GenerateSettings;
  loraModels: LoraModelConfig[];
  models: readonly ModelConfig[];
  projectId: string;
  selectedModel: GenerateModelConfig | undefined;
  supportedModels: GenerateModelConfig[];
  onCommitSettings: (nextSettings: GenerateSettings) => void;
  /** Stable; takes the project the pending edits belong to, which can differ from a stale closure's. */
  onPatchSettings: (patch: Partial<GenerateSettings>, projectId: string) => void;
}

export const GenerateSettingsForm = ({
  isLoadingModels,
  loadError,
  loraModels,
  models,
  onCommitSettings,
  onPatchSettings,
  projectId,
  selectedModel,
  settings,
  supportedModels,
}: GenerateSettingsFormProps) => {
  const ui = useGenerationUi();
  const isCanvasSource = ui.project.invocationSourceId === 'canvas';
  const [draft] = useState(() => createExternalStoreCore(settings));
  const latestSettingsRef = useRef(settings);
  const pendingUpdateRef = useRef<PendingGenerateSettingsUpdate>(null);
  const projectIdRef = useRef(projectId);
  const timeoutRef = useRef<number | null>(null);

  const clearPendingUpdate = () => {
    if (timeoutRef.current !== null) {
      window.clearTimeout(timeoutRef.current);
      timeoutRef.current = null;
    }

    pendingUpdateRef.current = null;
  };

  useLayoutEffect(() => {
    if (projectIdRef.current !== projectId) {
      projectIdRef.current = projectId;
      clearPendingUpdate();
      latestSettingsRef.current = settings;
      draft.setSnapshot(settings);
      return;
    }

    latestSettingsRef.current = settings;
    draft.setSnapshot(
      reuseEqualGenerateSettingsValues(
        draft.getSnapshot(),
        applyGenerateSettingsUpdate(settings, pendingUpdateRef.current)
      )
    );
  }, [draft, projectId, settings]);

  const flushPendingUpdate = useCallback(
    (shouldUpdateDraft = true) => {
      if (timeoutRef.current !== null) {
        window.clearTimeout(timeoutRef.current);
        timeoutRef.current = null;
      }

      const updateToCommit = pendingUpdateRef.current;

      pendingUpdateRef.current = null;

      if (updateToCommit) {
        const previousSettings = latestSettingsRef.current;
        const settingsToCommit = applyGenerateSettingsUpdate(latestSettingsRef.current, updateToCommit);

        latestSettingsRef.current = settingsToCommit;

        if (shouldUpdateDraft) {
          draft.setSnapshot(reuseEqualGenerateSettingsValues(draft.getSnapshot(), settingsToCommit));
        }

        onPatchSettings(getChangedGenerateSettingsPatch(previousSettings, settingsToCommit), projectIdRef.current);
      }
    },
    [draft, onPatchSettings]
  );

  useRegisterGenerateDraftFlusher(flushPendingUpdate);

  // The patch port is stable, so this flushes on unmount.
  useEffect(
    () => () => {
      if (timeoutRef.current !== null) {
        window.clearTimeout(timeoutRef.current);
      }

      flushPendingUpdate(false);
    },
    [flushPendingUpdate]
  );

  const scheduleCommitUpdate = useCallback(
    (update: GenerateSettingsUpdate) => {
      pendingUpdateRef.current = mergeGenerateSettingsUpdate(pendingUpdateRef.current, update);

      if (timeoutRef.current !== null) {
        window.clearTimeout(timeoutRef.current);
      }

      timeoutRef.current = window.setTimeout(() => {
        timeoutRef.current = null;
        flushPendingUpdate();
      }, GENERATE_INPUT_DEBOUNCE_MS);
    },
    [flushPendingUpdate]
  );

  const commit = useCallback(
    (update: GenerateSettingsUpdate) => {
      const nextSettings = applyGenerateSettingsUpdate(draft.getSnapshot(), mergeGenerateSettingsUpdate(null, update));

      draft.setSnapshot(nextSettings);
      scheduleCommitUpdate(update);
    },
    [draft, scheduleCommitUpdate]
  );

  const commitDebouncedDraftUpdate = useCallback(
    (update: GenerateSettingsUpdate) => {
      const pendingUpdate = mergeGenerateSettingsUpdate(pendingUpdateRef.current, update);
      const previousSettings = latestSettingsRef.current;
      const nextSettings = applyGenerateSettingsUpdate(latestSettingsRef.current, pendingUpdate);

      if (timeoutRef.current !== null) {
        window.clearTimeout(timeoutRef.current);
        timeoutRef.current = null;
      }

      pendingUpdateRef.current = null;
      latestSettingsRef.current = nextSettings;
      draft.setSnapshot(nextSettings);
      onPatchSettings(getChangedGenerateSettingsPatch(previousSettings, nextSettings), projectIdRef.current);
    },
    [draft, onPatchSettings]
  );

  const commitPromptDraftPatch = useCallback(
    (patch: Partial<GenerateSettings>) => {
      const pendingUpdate = mergeGenerateSettingsUpdate(pendingUpdateRef.current, patch);
      const previousSettings = latestSettingsRef.current;
      const nextSettings = applyGenerateSettingsUpdate(latestSettingsRef.current, pendingUpdate);

      if (timeoutRef.current !== null) {
        window.clearTimeout(timeoutRef.current);
        timeoutRef.current = null;
      }

      pendingUpdateRef.current = null;
      latestSettingsRef.current = nextSettings;
      onPatchSettings(getChangedGenerateSettingsPatch(previousSettings, nextSettings), projectIdRef.current);
    },
    [onPatchSettings]
  );

  const commitSettingsImmediately = useCallback(
    (requestedSettings: GenerateSettings) => {
      const previousSettings = latestSettingsRef.current;
      const settingsToCommit = getSettingsWithLatestPromptFields(
        requestedSettings,
        applyGenerateSettingsUpdate(latestSettingsRef.current, pendingUpdateRef.current)
      );

      if (timeoutRef.current !== null) {
        window.clearTimeout(timeoutRef.current);
        timeoutRef.current = null;
      }

      pendingUpdateRef.current = null;
      latestSettingsRef.current = settingsToCommit;
      draft.setSnapshot(settingsToCommit);

      if (!Object.is(previousSettings, settingsToCommit)) {
        onCommitSettings(settingsToCommit);
      }
    },
    [draft, onCommitSettings]
  );

  /** Folds pending edits under `patch` and hands the change to `send` now, so no late debounce can follow it. */
  const sendPatchNow = useCallback(
    (patch: Partial<GenerateSettings>, send: (patch: Partial<GenerateSettings>, projectId: string) => void) => {
      const previousSettings = latestSettingsRef.current;
      const nextSettings = applyGenerateSettingsPatch(
        applyGenerateSettingsUpdate(latestSettingsRef.current, pendingUpdateRef.current),
        patch
      );

      if (timeoutRef.current !== null) {
        window.clearTimeout(timeoutRef.current);
        timeoutRef.current = null;
      }

      pendingUpdateRef.current = null;
      latestSettingsRef.current = nextSettings;
      draft.setSnapshot(nextSettings);
      send(getChangedGenerateSettingsPatch(previousSettings, nextSettings), projectIdRef.current);
    },
    [draft]
  );

  const commitPatchImmediately = useCallback(
    (patch: Partial<GenerateSettings>) => sendPatchNow(patch, onPatchSettings),
    [onPatchSettings, sendPatchNow]
  );

  // A size reset lands at once, ahead of a pending size edit; on the canvas the frame keeps its centre, as for any
  // size.
  const commitSizeReset = useCallback(
    (patch: Partial<GenerateSettings>) => sendPatchNow(patch, onPatchSettings),
    [onPatchSettings, sendPatchNow]
  );

  // The route's own checks on the settings as the form shows them. On a Canvas source the width and height are the
  // frame, which the route reads from the Canvas and keeps in sync with them.
  const selectIssues = useCallback(
    (current: GenerateSettings): readonly GenerationIssue[] => {
      if (!selectedModel) {
        return NO_ISSUES;
      }

      const issues = getGenerateInvocationIssues(
        { ...current, model: selectedModel },
        {
          ...(isCanvasSource ? { canvasFrame: { height: current.height, width: current.width } } : {}),
          // An unread catalog would name every model as missing.
          ...(models.length > 0 ? { models } : {}),
        }
      );

      return issues.length > 0 ? issues : NO_ISSUES;
    },
    [isCanvasSource, models, selectedModel]
  );
  const issues = useExternalStoreSelector(draft.subscribe, draft.getSnapshot, selectIssues, areGenerationIssuesEqual);
  // Read when the fix runs, so it acts on the latest values rather than those the note rendered with.
  const applyIssueFix = useCallback(
    (fix: GenerationIssueFix) => commitPatchImmediately(getGenerationIssueFixPatch(draft.getSnapshot(), fix)),
    [commitPatchImmediately, draft]
  );

  return (
    <GenerateIssuesProvider applyFix={applyIssueFix} issues={issues}>
      <Stack gap={0}>
        {/* The prompt fields carry their own space below, which matches the side inset here. */}
        <Stack gap={1} px={2} pt={2}>
          <GenerateModelCard
            draft={draft}
            isLoadingModels={isLoadingModels}
            loadError={loadError}
            models={models}
            selectedModel={selectedModel}
            supportedModels={supportedModels}
            onCommitSettings={commitSettingsImmediately}
          />

          <GeneratePromptFields
            draft={draft}
            projectId={projectId}
            selectedModel={selectedModel}
            onCommit={commitPromptDraftPatch}
            onCommitImmediate={commitPatchImmediately}
          />
        </Stack>

        <GenerateDimensionFields
          draft={draft}
          projectId={projectId}
          selectedModel={selectedModel}
          onCommit={commit}
          onResetSize={commitSizeReset}
        />

        <GenerateRenderSection
          draft={draft}
          selectedModel={selectedModel}
          onCommit={commit}
          onCommitImmediate={commitPatchImmediately}
        />

        <GenerateGuidanceSection
          draft={draft}
          loraModels={loraModels}
          models={models}
          projectId={projectId}
          selectedModel={selectedModel}
          onCommitImmediate={commitPatchImmediately}
          onConceptCommit={commitDebouncedDraftUpdate}
          onReferenceCommit={commit}
        />

        {!isCanvasSource && selectedModel && getSuggestedControlKind(selectedModel.base) && (
          <GenerateExtraSection
            projectId={projectId}
            draft={draft}
            model={selectedModel}
            section="controls"
            onCommit={commit}
          />
        )}
        {selectedModel && isDetailerModel(selectedModel) && (
          <GenerateExtraSection
            projectId={projectId}
            draft={draft}
            model={selectedModel}
            section="detail"
            onCommit={commit}
          />
        )}

        <GenerateProviderOptionsSection draft={draft} selectedModel={selectedModel} onCommit={commit} />

        <GenerateComponentsSection draft={draft} selectedModel={selectedModel} onCommit={commitPatchImmediately} />

        <GenerateRefinerSection
          draft={draft}
          selectedModel={selectedModel}
          onCommit={commit}
          onCommitImmediate={commitPatchImmediately}
        />

        <GenerateAdvancedFields
          draft={draft}
          selectedModel={selectedModel}
          onCommit={commit}
          onCommitImmediate={commitPatchImmediately}
        />

        <GenerateCanvasSections />
      </Stack>
    </GenerateIssuesProvider>
  );
};
