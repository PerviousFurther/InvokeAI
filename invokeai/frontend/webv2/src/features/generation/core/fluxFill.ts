import type { BackendGraphContract, BackendInvocationContract } from '@features/generation/core/contracts';
import type { GraphOutput } from '@features/generation/core/familyGraph';

import { addEdge, addNode } from '@features/generation/core/graphBuilder';

/** An image a node reads: an uploaded image, or another node's image output. */
export type ImageInput = { image_name: string } | GraphOutput;

/**
 * Conditions a FLUX Fill denoise on an image and a keep mask (white = keep), the convention of Canvas masks and of
 * detail crops. Fill regenerates every pixel below white and takes no latents, noise or denoise mask; the backend
 * resizes both inputs to the denoise size. Returns the boolean regenerate mask, which callers invert for paste-back.
 */
export const addFluxFillConditioning = (
  graph: BackendGraphContract,
  args: { id: string; denoise: BackendInvocationContract; image: ImageInput; mask: ImageInput }
): BackendInvocationContract => {
  const { denoise, id, image, mask } = args;
  // Below white (cutoff 255) is True: regenerate.
  const maskTensor = addNode(graph, {
    cutoff: 255,
    id: `${id}_mask_tensor`,
    ...('node' in mask ? {} : { image: mask }),
    type: 'image_mask_to_tensor',
  });
  if ('node' in mask) {
    addEdge(graph, mask.node, mask.field, maskTensor, 'image');
  }
  const fill = addNode(graph, { id, ...('node' in image ? {} : { image }), type: 'flux_fill' });
  if ('node' in image) {
    addEdge(graph, image.node, image.field, fill, 'image');
  }
  addEdge(graph, maskTensor, 'mask', fill, 'mask');
  addEdge(graph, fill, 'fill_cond', denoise, 'fill_conditioning');
  return maskTensor;
};
