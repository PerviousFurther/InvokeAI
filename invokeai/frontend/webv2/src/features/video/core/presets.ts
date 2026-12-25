import type { GenerationModelCatalogItem } from '@features/generation/contracts';

import type { VideoWidgetValues } from './types';

import { normalizeVideoWidgetValues } from './settings';
import {
  getVideoModelSelectionResult,
  getVideoValidationIssues,
  isSupportedVideoModel,
  isVideoModelSelectable,
} from './videoPolicies';

const FIELDS = [
  'aspectRatioId',
  'targetResolution',
  'numFrames',
  'fps',
  'steps',
  'cfgScale',
  'autoDuration',
  'temporalUpsample',
  'h3TaskOverride',
] as const satisfies readonly (keyof VideoWidgetValues)[];

// Both directions use the same allowlist. Prompts and project-local media must never cross projects.
const parameters = (values: Pick<VideoWidgetValues, (typeof FIELDS)[number]> | Record<string, unknown>) =>
  Object.fromEntries(FIELDS.map((key) => [key, values[key]]));

export const captureVideoPreset = (values: VideoWidgetValues) => ({
  ...parameters(values),
  modelKey: values.model?.key,
  base: values.model?.base,
  hash: values.model?.hash,
  modelName: values.model?.name,
});

export const resolveVideoPreset = (
  preset: Record<string, unknown>,
  current: VideoWidgetValues,
  models: readonly GenerationModelCatalogItem[]
): VideoWidgetValues | null => {
  const model = models.find((candidate) => candidate.key === preset.modelKey);
  if (
    !model ||
    !isSupportedVideoModel(model) ||
    !isVideoModelSelectable(model) ||
    model.is_missing ||
    model.base !== preset.base ||
    (preset.hash && model.hash !== preset.hash)
  ) {
    return null;
  }

  const transition = getVideoModelSelectionResult({
    currentSettings: current,
    model,
    models,
    h3TaskOverride:
      preset.h3TaskOverride === 'ref2va' || preset.h3TaskOverride === 'fl2va' ? preset.h3TaskOverride : undefined,
  });
  if (transition.losses.length > 0) {
    return null;
  }
  const next = normalizeVideoWidgetValues({ ...transition.settings, ...parameters(preset), model });
  if (!next || FIELDS.some((key) => next[key] !== preset[key])) {
    return null;
  }
  const incompatible = getVideoValidationIssues(model, next).some((issue) =>
    issue.fields.some((field) => ['targetResolution', 'numFrames', 'fps', 'steps', 'cfg'].includes(field))
  );
  return incompatible ? null : next;
};
