/** Connect canvas inpaint sources to the shared control-adapter graph. */
import type { BackendGraphContract, BackendInvocationContract } from '@features/generation/core/contracts';
import type { ControlAdapterGraphOptions } from '@features/generation/core/graphBuilder';

import { addControlAdapters, addEdge, addNode } from '@features/generation/core/graphBuilder';

/** A node feeding an image input through an edge, or a fixed image field when no node produces it. */
export type ImageSource = { node: BackendInvocationContract; field: string } | { image_name: string };

/**
 * What the canvas inpaint and outpaint graphs regenerate: the image the denoise encodes, at processing size, and the
 * canvas mask as uploaded (white = keep). Adapters that condition on the region read both.
 */
export interface CanvasInpaintSources {
  image: ImageSource;
  mask: ImageSource;
}

/** Feeds `field` of `node` from `source`: an edge from the producing node, or the fixed image field. */
const feedImage = (
  graph: BackendGraphContract,
  node: BackendInvocationContract,
  field: string,
  source: ImageSource
): void => {
  if ('node' in source) {
    addEdge(graph, source.node, source.field, node, field);
  } else {
    node[field] = source;
  }
};

export interface AddControlLayersOptions extends Omit<ControlAdapterGraphOptions, 'conditionFunUnion'> {
  /**
   * Present when the canvas compiles in inpaint or outpaint mode. The Qwen-Image and FLUX.2 control nodes also
   * condition on the inpainted region and take them, except an InstantX Qwen-Image union; the other kinds ignore them.
   */
  inpaint?: CanvasInpaintSources;
}

export const addControlLayers = (
  graph: BackendGraphContract,
  { inpaint, ...options }: AddControlLayersOptions
): void => {
  addControlAdapters(graph, {
    ...options,
    conditionFunUnion: (node, layer) => {
      if (!inpaint) {
        return;
      }
      // The Fun union's inpainting condition; InstantX's Qwen-Image union has no input for one. The canvas mask is
      // white = keep and the node wants white = regenerate, so `img_lerp` 255 → 0 inverts it first, as the Anima
      // inpaint adapter does.
      const invertMask = addNode(graph, {
        id: `${layer.kind}_mask_${layer.id}`,
        max: 0,
        min: 255,
        type: 'img_lerp',
      });
      feedImage(graph, invertMask, 'image', inpaint.mask);
      feedImage(graph, node, 'inpaint_image', inpaint.image);
      addEdge(graph, invertMask, 'image', node, 'inpaint_mask');
    },
  });
};
