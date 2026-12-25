import type { AccountScope } from '@platform/state/accountLifecycle';

import { getGalleryImageFullPath, getGalleryImageThumbnailPath } from '@features/gallery/core/imagePaths';
import { captureAccountScope } from '@platform/state/accountLifecycle';
import { absolutizeApiUrl, apiFetch } from '@platform/transport/http';

export const getGalleryImageThumbnailUrl = (imageName: string): string =>
  absolutizeApiUrl(getGalleryImageThumbnailPath(imageName));

export const getGalleryImageFullUrl = (imageName: string): string =>
  absolutizeApiUrl(getGalleryImageFullPath(imageName));

// Object URLs are page-local rendering resources. Never substitute them for the canonical URLs in Gallery data.
const MAX_IDLE_BYTES = 128 * 1024 * 1024;
const MAX_IDLE_IMAGES = 32;

interface PreviewImageEntry {
  controller: AbortController;
  listeners: Set<() => void>;
  blob?: Blob;
  src?: string;
}

type PreviewImages = Map<string, PreviewImageEntry>;
const previewSessions = new WeakMap<AccountScope, PreviewImages>();

const discardPreviewImage = (images: PreviewImages, name: string, entry: PreviewImageEntry, failed = false) => {
  images.delete(name);
  entry.controller.abort();
  if (entry.src) {
    URL.revokeObjectURL(entry.src);
  }
  // An empty data URL raises the same img error as a decode failure, without another network request.
  entry.blob = undefined;
  entry.src = failed ? 'data:,' : undefined;
  entry.listeners.forEach((notify) => notify());
};

const loadPreviewImage = async (images: PreviewImages, name: string, entry: PreviewImageEntry, search = '') => {
  const { signal } = entry.controller;
  try {
    const response = await apiFetch(getGalleryImageFullPath(name) + search, { signal });
    const blob = await response.blob();
    signal.throwIfAborted();
    if (blob.type.startsWith('image/') && blob.size) {
      entry.src = URL.createObjectURL(blob);
      entry.blob = blob;
    }
  } catch {
    // The existing image recovery probe owns retries.
  }
  if (signal.aborted) {
    return;
  }
  if (!entry.src) {
    discardPreviewImage(images, name, entry, true);
    return;
  }
  entry.listeners.forEach((notify) => notify());
};

export const removePreviewImages = (names: readonly string[]) => {
  const images = previewSessions.get(captureAccountScope());
  if (!images) {
    return;
  }
  for (const name of names) {
    const entry = images.get(name);
    if (entry) {
      discardPreviewImage(images, name, entry);
    }
  }
};

const releasePreviewImage = (images: PreviewImages, name: string, entry: PreviewImageEntry) => {
  if (entry.listeners.size || images.get(name) !== entry) {
    return;
  }
  if (!entry.blob || entry.blob.size > MAX_IDLE_BYTES) {
    discardPreviewImage(images, name, entry);
    return;
  }

  // Most recently released first. Mounted images and immediate neighbors stay pinned.
  images.delete(name);
  images.set(name, entry);
  let bytes = 0;
  let count = 0;
  for (const [key, image] of [...images].reverse()) {
    if (image.listeners.size) {
      continue;
    }
    bytes += image.blob?.size ?? 0;
    count += 1;
    if (bytes > MAX_IDLE_BYTES || count > MAX_IDLE_IMAGES) {
      discardPreviewImage(images, key, image);
    }
  }
};

const sessionFor = (owner: AccountScope) => {
  const existing = previewSessions.get(owner);
  if (existing) {
    return existing;
  }
  const images: PreviewImages = new Map();
  previewSessions.set(owner, images);
  owner.signal.addEventListener(
    'abort',
    () => images.forEach((entry, name) => discardPreviewImage(images, name, entry)),
    {
      once: true,
    }
  );
  return images;
};

const getOrLoadOriginal = (images: PreviewImages, name: string, search = '') => {
  let entry = images.get(name);
  if (!entry) {
    entry = { controller: new AbortController(), listeners: new Set() };
    images.set(name, entry);
    void loadPreviewImage(images, name, entry, search);
  }
  return entry;
};

export const readGalleryOriginal = async (owner: AccountScope, name: string, url: string): Promise<Blob> => {
  owner.signal.throwIfAborted();
  if (url !== getGalleryImageFullUrl(name)) {
    const response = await fetch(url, { signal: owner.signal });
    if (!response.ok) {
      throw new Error(`Failed to load image (${response.status}).`);
    }
    return response.blob();
  }

  const images = sessionFor(owner);
  const entry = getOrLoadOriginal(images, name);
  // Pin until this reader takes the Blob, even if Preview navigates away during the request.
  let ready: (() => void) | undefined;
  try {
    if (!entry.blob) {
      await new Promise<void>((resolve) => {
        ready = resolve;
        entry.listeners.add(resolve);
      });
    }
    if (!entry.blob) {
      throw new Error('Failed to load image.');
    }
    return entry.blob;
  } finally {
    if (ready) {
      entry.listeners.delete(ready);
    }
    releasePreviewImage(images, name, entry);
  }
};

export const previewImageSource = (owner: AccountScope, name: string, url: string | undefined, prefetch: boolean) => {
  const canonical = name && getGalleryImageFullUrl(name);
  if (!url || (url !== canonical && !url.startsWith(`${canonical}?gallery_image_recovery=`))) {
    return { cached: false, onError: undefined, getSnapshot: () => url, subscribe: () => () => undefined };
  }
  const search = url.slice(canonical.length);
  const current = () => previewSessions.get(owner)?.get(name);
  const cached = Boolean(current()?.src);
  let observed: PreviewImageEntry | undefined;
  const getSnapshot = () => (prefetch ? undefined : (observed ?? current())?.src);
  const subscribe = (notify: () => void) => {
    if (owner.signal.aborted) {
      return () => undefined;
    }
    const images = sessionFor(owner);
    const entry = getOrLoadOriginal(images, name, search);
    observed = entry;
    entry.listeners.add(notify);
    return () => {
      observed = undefined;
      entry.listeners.delete(notify);
      // A navigation commit can hand a pending neighbor read directly to the stage.
      queueMicrotask(() => releasePreviewImage(images, name, entry));
    };
  };
  const onError = () => {
    const images = previewSessions.get(owner);
    if (images && observed && images.get(name) === observed) {
      discardPreviewImage(images, name, observed);
    }
  };
  return { cached, getSnapshot, onError, subscribe };
};
