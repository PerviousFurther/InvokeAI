export {
  GalleryDragScope,
  getGalleryBoardDropData,
  getGalleryBoardDropId,
  getGalleryItemDragData,
  getGalleryItemDragId,
  getGalleryItemRefsOutsideBoard,
  isGalleryBoardDropData,
  isGalleryImageDragData,
  isGalleryItemDragData,
  isSingleGalleryImageDragData,
  isSingleGalleryVideoDragData,
  resolveGalleryBoardDrop,
  useGalleryImageDroppable,
  useGalleryItemDroppable,
  type GalleryBoardDropData,
  type GalleryBoardDropResolution,
  type GalleryImageDragData,
  type GalleryImageDragItem,
  type GalleryItemDragData,
  type GalleryItemDragId,
  type GalleryItemDragSource,
} from './ui/galleryDnd';

export { readGalleryOriginal } from './data/imageUrls';
export { GalleryDragCursor } from './ui/GalleryDragCursor';

import { captureAccountScope } from '@platform/state/accountLifecycle';
import { useMemo, useSyncExternalStore } from 'react';

import { getGalleryImageFullUrl, getGalleryImageThumbnailUrl, previewImageSource } from './data/imageUrls';
import { getGalleryVideoFullUrl, getGalleryVideoThumbnailUrl } from './data/videoUrls';

export const galleryImageUrls = {
  full: getGalleryImageFullUrl,
  thumbnail: getGalleryImageThumbnailUrl,
} as const;

export const galleryVideoUrls = {
  full: getGalleryVideoFullUrl,
  thumbnail: getGalleryVideoThumbnailUrl,
} as const;

export { abortGalleryLocatorRequests, createGalleryLocatorRequest, type GalleryLocatorRequest } from './core/selection';

export const usePreviewImage = (name: string, url?: string, prefetch = false) => {
  const owner = captureAccountScope();
  const source = useMemo(() => previewImageSource(owner, name, url, prefetch), [name, owner, prefetch, url]);
  const src = useSyncExternalStore(source.subscribe, source.getSnapshot);
  return { cached: source.cached, onError: source.onError, src };
};
