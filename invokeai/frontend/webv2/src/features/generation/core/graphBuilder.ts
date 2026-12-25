import type {
  BackendGraphContract,
  BackendGraphEdgeContract,
  BackendInvocationContract,
  GenerationProjectSettings,
} from '@features/generation/core/contracts';

import type { SupportedGenerateBase } from './baseGenerationPolicies';
import type { FamilyGraph, FamilyLatentSpace } from './familyGraph';
import type {
  ControlLayerGraphInput,
  GenerateLora,
  GenerateModelConfig,
  GenerateSettings,
  MainModelConfig,
} from './types';

import { coerceSchedulerForGraph } from './baseGenerationPolicies';
import { createControlValidationSequence } from './canvas/controlValidation';
import { isLoraCompatibleWithModel } from './settings';

const now = (): string => new Date().toISOString();

export const createId = (prefix: string): string =>
  `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;

export const addNode = <T extends BackendInvocationContract>(graph: BackendGraphContract, node: T): T => {
  graph.nodes[node.id] = {
    is_intermediate: true,
    use_cache: true,
    ...node,
  };

  return graph.nodes[node.id] as T;
};

export const addEdge = (
  graph: BackendGraphContract,
  source: BackendInvocationContract,
  sourceField: string,
  destination: BackendInvocationContract,
  destinationField: string
): BackendGraphEdgeContract => {
  const edge = {
    destination: { field: destinationField, node_id: destination.id },
    source: { field: sourceField, node_id: source.id },
  };
  graph.edges.push(edge);

  return edge;
};

/** Rename every matching node ID and edge reference. */
export const renameNode = (graph: BackendGraphContract, oldId: string, newId: string): BackendInvocationContract => {
  const node = graph.nodes[oldId];
  if (!node) {
    throw new Error(`Could not find the "${oldId}" node to rename.`);
  }
  delete graph.nodes[oldId];
  node.id = newId;
  graph.nodes[newId] = node;
  for (const edge of graph.edges) {
    if (edge.source.node_id === oldId) {
      edge.source.node_id = newId;
    }
    if (edge.destination.node_id === oldId) {
      edge.destination.node_id = newId;
    }
  }
  return node;
};

/**
 * Makes `output` the graph's `canvas_output`, the node result hydration follows. The node that held the id is renamed
 * to `retiredId` and made intermediate, and its metadata edge moves to `output` so the saved record stays on the node
 * that emits the final image. Edges into `output` are the caller's; the retired node keeps its edges under its new id.
 */
export const replaceCanvasOutput = (
  graph: BackendGraphContract,
  retiredId: string,
  output: { type: string; [key: string]: unknown }
): { output: BackendInvocationContract; retired: BackendInvocationContract } => {
  const retired = renameNode(graph, 'canvas_output', retiredId);
  retired.is_intermediate = true;

  const next = addNode(graph, { ...output, id: 'canvas_output' });
  const metadataEdge = graph.edges.find(
    (edge) => edge.destination.node_id === retiredId && edge.destination.field === 'metadata'
  );
  if (metadataEdge) {
    metadataEdge.destination.node_id = next.id;
  }

  return { output: next, retired };
};

/**
 * Chains the project's optional output filters after the image the graph ends on. Each filter in turn takes over
 * `canvas_output`, so the last one is the durable result and the unfiltered image becomes intermediate.
 */
export const addOutputPostprocessors = (
  graph: BackendGraphContract,
  projectSettings: Pick<GenerationProjectSettings, 'useNsfwChecker' | 'useWatermark'>,
  outputIsIntermediate: boolean
): void => {
  const filters = [
    ...(projectSettings.useNsfwChecker ? ['img_nsfw'] : []),
    ...(projectSettings.useWatermark ? ['img_watermark'] : []),
  ];
  let retiredId = 'canvas_unfiltered_output';

  for (const type of filters) {
    const { output, retired } = replaceCanvasOutput(graph, retiredId, {
      is_intermediate: outputIsIntermediate,
      type,
      use_cache: false,
    });

    addEdge(graph, retired, 'image', output, 'image');
    retiredId = `canvas_${type}`;
  }
};

export const getActiveCompatibleLoras = (
  settings: Pick<GenerateSettings, 'loras'>,
  model: GenerateModelConfig
): GenerateLora[] => settings.loras.filter((lora) => lora.isEnabled && isLoraCompatibleWithModel(lora.model, model));

export const toModelIdentifier = (
  model: { base: string; key: string; name: string; type: string } & Record<string, unknown>
) => ({
  base: model.base,
  key: model.key,
  name: model.name,
  type: model.type,
  ...(typeof model.hash === 'string' ? { hash: model.hash } : {}),
  ...(typeof model.submodel_type === 'string' ? { submodel_type: model.submodel_type } : {}),
});

const isSingleTransformerWanModel = (model: Pick<MainModelConfig, 'variant'> | null | undefined): boolean =>
  model?.variant === 'ti2v_5b';

export const hasDistinctWanLowNoiseWeight = (
  lora: Pick<GenerateLora, 'lowNoiseWeight' | 'target' | 'weight'>,
  model: Pick<MainModelConfig, 'variant'> | null | undefined
): lora is Pick<GenerateLora, 'target' | 'weight'> & { lowNoiseWeight: number; target: 'both' } =>
  !isSingleTransformerWanModel(model) &&
  lora.target === 'both' &&
  lora.lowNoiseWeight !== undefined &&
  lora.lowNoiseWeight !== lora.weight;

export const toMetadataLora = (
  lora: Pick<GenerateLora, 'lowNoiseWeight' | 'model' | 'target' | 'weight'>,
  model: Pick<MainModelConfig, 'variant'> | null | undefined
) => ({
  model: toModelIdentifier(lora.model),
  weight: lora.weight,
  ...(lora.target ? { target: lora.target } : {}),
  ...(hasDistinctWanLowNoiseWeight(lora, model) ? { low_noise_weight: lora.lowNoiseWeight } : {}),
});

/**
 * The LoRAs a graph loads, as metadata records them. Read from the graph rather than the settings, so a record names
 * only concepts that reached inference; a family whose graph has no LoRA loader loads none.
 */
export const getLoadedLoras = (graph: BackendGraphContract) => {
  const selectorLoras = Object.values(graph.nodes)
    .filter((node) => node.type === 'lora_selector')
    .map((node) => ({ model: node.lora, weight: node.weight }));

  const wanLoaderLoras: Record<string, unknown>[] = [];
  const wanIndexByKey = new Map<string, number>();

  for (const node of Object.values(graph.nodes)) {
    if (node.type !== 'wan_lora_loader' || !node.lora || typeof node.lora !== 'object') {
      continue;
    }

    const loraModel = node.lora as { key?: unknown };
    const key = typeof loraModel.key === 'string' ? loraModel.key : null;
    const target = node.target === 'high' || node.target === 'low' || node.target === 'both' ? node.target : undefined;
    const weight = node.weight as number;
    const existingIndex = key !== null ? wanIndexByKey.get(key) : undefined;

    if (existingIndex !== undefined) {
      const existing = wanLoaderLoras[existingIndex]!;
      if ((existing.target === 'high' && target === 'low') || (existing.target === 'low' && target === 'high')) {
        const highWeight = existing.target === 'high' ? (existing.weight as number) : weight;
        const lowWeight = existing.target === 'low' ? (existing.weight as number) : weight;
        wanLoaderLoras[existingIndex] = {
          model: existing.model,
          weight: highWeight,
          target: 'both',
          ...(lowWeight !== highWeight ? { low_noise_weight: lowWeight } : {}),
        };
        continue;
      }
    }

    if (key !== null) {
      wanIndexByKey.set(key, wanLoaderLoras.length);
    }
    wanLoaderLoras.push({
      model: node.lora,
      weight,
      ...(target !== undefined ? { target } : {}),
    });
  }

  return [...selectorLoras, ...wanLoaderLoras];
};

/**
 * The component-model fields of the loader nodes a graph can hold, and the metadata key recall reads each from. A
 * loader field missing here reaches inference unrecorded, so a builder that adds one extends this table.
 * The main loaders' own `model` is the main model, which the record holds as `model`.
 */
export const RECORDED_COMPONENT_FIELDS: Readonly<Record<string, Readonly<Record<string, readonly string[]>>>> = {
  anima_model_loader: {
    qwen3_5_encoder_model: ['qwen3_5_encoder'],
    qwen3_encoder_model: ['qwen3_encoder'],
    vae_model: ['vae'],
  },
  ernie_image_model_loader: { text_encoder_model: ['mistral_encoder'], vae_model: ['vae'] },
  flux2_dev_model_loader: {
    mistral_encoder_model: ['mistral_encoder'],
    mistral_source_model: ['mistral_source'],
    vae_model: ['vae'],
  },
  flux2_klein_model_loader: {
    qwen3_encoder_model: ['qwen3_encoder'],
    qwen3_source_model: ['qwen3_source'],
    vae_model: ['vae'],
  },
  flux3_model_loader: { qwen3_vl_encoder_model: ['qwen3_vl_encoder'], vae_model: ['vae'] },
  flux3_prompt_upsampler: { upsampler_model: ['flux3_prompt_upsampler'] },
  flux_model_loader: {
    clip_embed_model: ['clip_embed_model'],
    t5_encoder_model: ['t5_encoder'],
    vae_model: ['vae'],
  },
  gemma2_encoder_loader: { gemma2_model: ['gemma2_encoder'] },
  ideogram4_model_loader: {
    qwen3_vl_encoder_model: ['qwen3_vl_encoder'],
    unconditional_model: ['ideogram4_unconditional_model'],
    vae_model: ['vae'],
  },
  krea2_model_loader: {
    qwen3_vl_encoder_model: ['qwen3_vl_encoder'],
    qwen3_vl_vision_tower_model: ['qwen3_vl_vision_tower'],
    vae_model: ['vae'],
  },
  moss_image_model_loader: { qwen3_5_encoder_model: ['qwen3_5_encoder'], vae_model: ['vae'] },
  pid_decoder_loader: { pid_decoder_model: ['pid_decoder'] },
  qwen_image_2_1_model_loader: {
    qwen3_vl_encoder_model: ['qwen3_vl_encoder'],
    qwen3_vl_vision_tower_model: ['qwen3_vl_vision_tower'],
    vae_model: ['vae'],
  },
  qwen_image_model_loader: {
    component_source: ['qwen_image_component_source'],
    qwen_vl_encoder_model: ['qwen_image_qwen_vl_encoder'],
    // Older recall reads the VAE of a Qwen-Image record from the alias.
    vae_model: ['vae', 'qwen_image_vae'],
  },
  sd3_model_loader: {
    clip_g_model: ['clip_g_model'],
    clip_l_model: ['clip_l_model'],
    t5_encoder_model: ['t5_encoder'],
    vae_model: ['vae'],
  },
  sdxl_refiner_model_loader: { model: ['refiner_model'] },
  vae_loader: { vae_model: ['vae'] },
  wan_model_loader: {
    component_source: ['wan_component_source'],
    transformer_low_noise_model: ['wan_transformer_low_noise'],
    vae_model: ['vae'],
    wan_t5_encoder_model: ['wan_t5_encoder_model'],
  },
  z_image_model_loader: {
    qwen3_encoder_model: ['qwen3_encoder'],
    qwen3_source_model: ['qwen3_source'],
    vae_model: ['vae'],
  },
};

/**
 * The component models a graph loads, under the metadata keys recall reads. Read from the graph rather than the
 * settings, so a record names only what reached a loader; a loader field without a value records nothing.
 */
export const getRecordedComponents = (graph: BackendGraphContract): Record<string, unknown> => {
  const components: Record<string, unknown> = {};

  for (const node of Object.values(graph.nodes)) {
    for (const [field, keys] of Object.entries(RECORDED_COMPONENT_FIELDS[node.type] ?? {})) {
      const value = node[field];

      if (value !== undefined && value !== null) {
        for (const key of keys) {
          components[key] = value;
        }
      }
    }
  }

  return components;
};

/**
 * The VAE precision the graph ran with, read from the nodes that take one: an encode, a decode, or an SD gradient mask
 * carry an `fp32` switch, and no other family's node does. A graph with none, such as a PiD decode with no encode,
 * used no precision and records none.
 */
export const getRecordedVaePrecision = (graph: BackendGraphContract): { vae_precision?: 'fp16' | 'fp32' } => {
  const switches = Object.values(graph.nodes).flatMap((node) => (typeof node.fp32 === 'boolean' ? [node.fp32] : []));

  return switches.length > 0 ? { vae_precision: switches.includes(true) ? 'fp32' : 'fp16' } : {};
};

export const addMetadata = (
  graph: BackendGraphContract,
  outputNode: BackendInvocationContract,
  settings: GenerateSettings,
  model: GenerateModelConfig,
  generationMode: string | null,
  projectSettings: GenerationProjectSettings & { randDevice?: string },
  extras: Record<string, unknown> = {}
): BackendInvocationContract => {
  const loadedLoras = getLoadedLoras(graph);
  const scheduler = coerceSchedulerForGraph(model, settings.scheduler);
  const metadata = addNode(graph, {
    cfg_scale: settings.cfgScale,
    cfg_rescale_multiplier: settings.cfgRescaleMultiplier,
    ...(generationMode ? { generation_mode: generationMode } : {}),
    height: settings.height,
    id: createId('core_metadata'),
    model,
    rand_device: projectSettings.randDevice ?? (projectSettings.useCpuNoise ? 'cpu' : 'cuda'),
    scheduler,
    seamless_x: settings.seamlessXAxis,
    seamless_y: settings.seamlessYAxis,
    steps: settings.steps,
    type: 'core_metadata',
    width: settings.width,
    ...extras,
    ...getRecordedComponents(graph),
    ...getRecordedVaePrecision(graph),
    ...(loadedLoras.length ? { loras: loadedLoras } : {}),
    ...(model.base === 'sdxl' ? {} : { clip_skip: settings.clipSkip }),
  });

  addEdge(graph, graph.nodes.seed, 'value', metadata, 'seed');
  addEdge(graph, graph.nodes.positive_prompt, 'value', metadata, 'positive_prompt');
  if (graph.nodes.negative_prompt) {
    addEdge(graph, graph.nodes.negative_prompt, 'value', metadata, 'negative_prompt');
  }
  addEdge(graph, metadata, 'metadata', outputNode, 'metadata');
  return metadata;
};

export const toGraphContract = (backendGraph: BackendGraphContract, label: string) => ({
  backendGraph,
  edges: backendGraph.edges.map((edge, index) => ({
    id: `edge-${index}`,
    sourceField: edge.source.field,
    sourceNodeId: edge.source.node_id,
    targetField: edge.destination.field,
    targetNodeId: edge.destination.node_id,
    ...(edge.type ? { type: edge.type } : {}),
  })),
  id: backendGraph.id,
  label,
  nodes: Object.values(backendGraph.nodes).map(({ id, type, ...inputs }) => ({ id, inputs, type })),
  updatedAt: now(),
  version: 1 as const,
});

const LLLITE_COLLECTOR_NODE_ID = 'control_lllite_collector';

export interface ControlAdapterGraphOptions {
  /** The main model base — selects the adapter nodes and support. */
  base: SupportedGenerateBase;
  /** The family's base denoise, which every control adapter feeds. */
  denoise: BackendInvocationContract;
  /**
   * The main model variant (a FLUX `dev_fill` blocks Control LoRA; a Qwen-Image `edit` blocks its control; FLUX.2's
   * control needs `dev`).
   */
  modelVariant?: string;
  /** The valid, resolved control layers to graft (in document order). */
  layers: readonly ControlLayerGraphInput[];
  conditionFunUnion?: (node: BackendInvocationContract, layer: ControlLayerGraphInput) => void;
  /** The family's latent space and denoise size; a Krea-2 Control LoRA encodes its control image with them. */
  latents: FamilyLatentSpace | null;
  denoiseSize: FamilyGraph['denoiseSize'];
}

/**
 * The Fun-ControlNet-Union nodes (`qwen_image_control`, `flux2_control`): the control image, plus the region being
 * regenerated when the canvas inpaints or outpaints (not for an InstantX Qwen-Image union, which conditions on the
 * control image alone), wired straight to the denoise's single `control` field. Validation admits one per generation,
 * so there is no collector.
 */
const addFunUnionControl = (
  graph: BackendGraphContract,
  denoise: BackendInvocationContract,
  layer: ControlLayerGraphInput,
  type: 'qwen_image_control' | 'flux2_control',
  conditionFunUnion: ControlAdapterGraphOptions['conditionFunUnion']
): void => {
  const node = addNode(graph, {
    begin_step_percent: layer.beginEndStepPct[0],
    control_context_scale: layer.weight,
    control_model: layer.model,
    end_step_percent: layer.beginEndStepPct[1],
    id: `${type}_${layer.id}`,
    image: { image_name: layer.imageName },
    type,
  });
  if (layer.modelControlArchitecture !== 'instantx_union') {
    conditionFunUnion?.(node, layer);
  }
  addEdge(graph, node, 'control', denoise, 'control');
};

/**
 * Krea-2's Control LoRA conditions on the control image's latents, encoded with the graph's VAE at exactly the denoise
 * size (the denoise refuses any other), so the encode resizes the image to it.
 */
const addKrea2ControlLora = (
  graph: BackendGraphContract,
  denoise: BackendInvocationContract,
  layer: ControlLayerGraphInput,
  latents: FamilyLatentSpace | null,
  size: FamilyGraph['denoiseSize']
): void => {
  // `krea2_denoise` turns a weight-0 Control LoRA off, so its encode would be wasted work.
  if (layer.weight === 0) {
    return;
  }
  if (!latents) {
    throw new Error('A Krea-2 Control LoRA needs the graph VAE to encode its control image.');
  }
  const encode = addNode(graph, {
    height: size.height,
    id: `control_lora_i2l_${layer.id}`,
    image: { image_name: layer.imageName },
    type: latents.encodeType,
    width: size.width,
  });
  addEdge(graph, latents.vae.node, latents.vae.field, encode, 'vae');
  const node = addNode(graph, {
    id: `control_lora_${layer.id}`,
    lora: layer.model,
    type: 'krea2_control_lora',
    weight: layer.weight,
  });
  addEdge(graph, encode, 'latents', node, 'control_latents');
  addEdge(graph, node, 'control_lora', denoise, 'control_lora');
};

/**
 * The one collector every Anima ControlNet-LLLite adapter joins. `anima_denoise.control_lllite` takes one field or a
 * list, and the denoiser applies each model once, so control layers and the canvas inpaint adapter share it.
 */
export const getOrAddLliteCollector = (
  graph: BackendGraphContract,
  denoise: BackendInvocationContract
): BackendInvocationContract => {
  const existing = graph.nodes[LLLITE_COLLECTOR_NODE_ID];
  if (existing) {
    return existing;
  }
  const collector = addNode(graph, { id: LLLITE_COLLECTOR_NODE_ID, type: 'collect' });
  addEdge(graph, collector, 'collection', denoise, 'control_lllite');
  return collector;
};

const controlNetNodeType = (base: string): string => (base === 'flux' ? 'flux_controlnet' : 'controlnet');

/** Validate defensively through the shared policy before graph wiring. */
export const addControlAdapters = (graph: BackendGraphContract, options: ControlAdapterGraphOptions): void => {
  const { base, denoise, denoiseSize, conditionFunUnion, latents, layers, modelVariant } = options;

  let controlNetCollector: BackendInvocationContract | null = null;
  let t2iAdapterCollector: BackendInvocationContract | null = null;
  const validate = createControlValidationSequence({ base, variant: modelVariant });

  const ensureControlNetCollector = (): BackendInvocationContract => {
    if (!controlNetCollector) {
      controlNetCollector = addNode(graph, { id: 'control_net_collector', type: 'collect' });
      addEdge(graph, controlNetCollector, 'collection', denoise, 'control');
    }
    return controlNetCollector;
  };

  const ensureT2iAdapterCollector = (): BackendInvocationContract => {
    if (!t2iAdapterCollector) {
      t2iAdapterCollector = addNode(graph, { id: 't2i_adapter_collector', type: 'collect' });
      addEdge(graph, t2iAdapterCollector, 'collection', denoise, 't2i_adapter');
    }
    return t2iAdapterCollector;
  };

  for (const layer of layers) {
    const reason = validate({
      adapterModel: { ...layer.model, cond_in_channels: layer.modelCondInChannels },
      beginEndStepPct: layer.beginEndStepPct,
      kind: layer.kind,
      weight: layer.weight,
    });
    if (reason) {
      throw new Error(`Invalid control layer: ${reason}`);
    }

    if (layer.kind === 'controlnet') {
      const node = addNode(graph, {
        begin_step_percent: layer.beginEndStepPct[0],
        control_model: layer.model,
        control_weight: layer.weight,
        end_step_percent: layer.beginEndStepPct[1],
        id: `control_net_${layer.id}`,
        image: { image_name: layer.imageName },
        resize_mode: 'just_resize',
        type: controlNetNodeType(base),
        // FLUX ControlNet has no control_mode; SD-family carries it. A FLUX union model takes its InstantX mode.
        ...(base === 'flux'
          ? typeof layer.instantxControlMode === 'number'
            ? { instantx_control_mode: layer.instantxControlMode }
            : {}
          : { control_mode: layer.controlMode ?? 'balanced' }),
      });
      addEdge(graph, node, 'control', ensureControlNetCollector(), 'item');
    } else if (layer.kind === 't2i_adapter') {
      const node = addNode(graph, {
        begin_step_percent: layer.beginEndStepPct[0],
        end_step_percent: layer.beginEndStepPct[1],
        id: `t2i_adapter_${layer.id}`,
        image: { image_name: layer.imageName },
        resize_mode: 'just_resize',
        t2i_adapter_model: layer.model,
        type: 't2i_adapter',
        weight: layer.weight,
      });
      addEdge(graph, node, 't2i_adapter', ensureT2iAdapterCollector(), 'item');
    } else if (layer.kind === 'control_lora' && base === 'krea-2') {
      addKrea2ControlLora(graph, denoise, layer, latents, denoiseSize);
    } else if (layer.kind === 'control_lora') {
      const node = addNode(graph, {
        id: `control_lora_${layer.id}`,
        image: { image_name: layer.imageName },
        lora: layer.model,
        type: 'flux_control_lora_loader',
        weight: layer.weight,
      });
      addEdge(graph, node, 'control_lora', denoise, 'control_lora');
    } else if (layer.kind === 'anima_lllite') {
      // No mask: a control layer supplies a control image, and validation admits only 3-channel adapters.
      const node = addNode(graph, {
        begin_step_percent: layer.beginEndStepPct[0],
        control_model: layer.model,
        end_step_percent: layer.beginEndStepPct[1],
        id: `anima_lllite_${layer.id}`,
        image: { image_name: layer.imageName },
        type: 'anima_lllite',
        weight: layer.weight,
      });
      addEdge(graph, node, 'control', getOrAddLliteCollector(graph, denoise), 'item');
    } else if (layer.kind === 'qwen_image_control' || layer.kind === 'flux2_control') {
      addFunUnionControl(graph, denoise, layer, layer.kind, conditionFunUnion);
    } else {
      const node = addNode(graph, {
        begin_step_percent: layer.beginEndStepPct[0],
        control_context_scale: layer.weight,
        control_model: layer.model,
        end_step_percent: layer.beginEndStepPct[1],
        id: `z_image_control_${layer.id}`,
        image: { image_name: layer.imageName },
        type: 'z_image_control',
      });
      addEdge(graph, node, 'control', denoise, 'control');
    }
  }
};
