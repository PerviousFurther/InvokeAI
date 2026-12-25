import type { GenerateModelConfig, GenerateSettings } from './types';

/**
 * Bases ADetailer refines on. Each has an image-to-image pipeline (graph.ts types its pipeline table against this
 * list) that either encodes the crop into latents a denoise mask can gate, or is FLUX Fill, which is conditioned on the
 * crop and its mask. Other image-to-image families join once their masked denoise is covered.
 */
export const DETAILER_BASES = ['flux', 'moss-image', 'qwen-image', 'sd-1', 'sdxl'] as const;

export type DetailerBase = (typeof DETAILER_BASES)[number];

export const isDetailerBase = (base: string): base is DetailerBase =>
  (DETAILER_BASES as readonly string[]).includes(base);

/** Whether ADetailer can refine this model's images; the panel shows its section only for these. */
export const isDetailerModel = (model: Pick<GenerateModelConfig, 'base' | 'type'>): boolean =>
  model.type !== 'external_image_generator' && isDetailerBase(model.base);

/** Why enabled detail passes cannot run with this model and these settings, or null when they can. */
export const getDetailerBlocker = (
  model: Pick<GenerateModelConfig, 'base' | 'type'>,
  settings: Pick<GenerateSettings, 'layerDiffusionEnabled'>
): 'base' | 'layerDiffusion' | null => {
  if (!isDetailerModel(model)) {
    return 'base';
  }
  // The pasted-back crops carry no alpha, so they would cut opaque patches into the transparent decode.
  return model.base === 'sdxl' && settings.layerDiffusionEnabled === true ? 'layerDiffusion' : null;
};
