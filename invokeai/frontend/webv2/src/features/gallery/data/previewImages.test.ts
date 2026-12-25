import { accountLifecycle, captureAccountScope } from '@platform/state/accountLifecycle';
import { QueryClient } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { getGalleryImageFullUrl, previewImageSource, readGalleryOriginal, removePreviewImages } from './imageUrls';
import { patchGalleryItemCaches, refreshGalleryThumbnails } from './queryCache';

const image = () => new Response('pixels', { headers: { 'Content-Type': 'image/png' } });
const request = vi.fn<typeof fetch>();
const read = (name: string, prefetch = false) =>
  previewImageSource(captureAccountScope(), name, getGalleryImageFullUrl(name), prefetch);

const deferred = <T>() => {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
};

const load = async (name: string) => {
  const source = read(name);
  const ready = deferred<void>();
  const release = source.subscribe(ready.resolve);
  if (!source.getSnapshot()) {
    await ready.promise;
  }
  expect(source.getSnapshot()).toMatch(/^blob:/);
  return { ...source, release };
};

describe('Preview original image lifetime', () => {
  beforeEach(() => {
    accountLifecycle.activate('owner');
    vi.stubGlobal(
      'fetch',
      request.mockReset().mockImplementation(() => Promise.resolve(image()))
    );
  });

  afterEach(() => {
    accountLifecycle.invalidate();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('shares an in-flight preview after navigation and returns its original bytes on later copies', async () => {
    const response = deferred<Response>();
    request.mockReturnValueOnce(response.promise);
    const release = read('a').subscribe(vi.fn());
    const copy = () => readGalleryOriginal(captureAccountScope(), 'a', getGalleryImageFullUrl('a'));
    const pending = copy();
    release();
    await Promise.resolve();
    response.resolve(image());
    const blob = await pending;
    expect(await blob.text()).toBe('pixels');
    expect(await copy()).toBe(blob);
    expect(request).toHaveBeenCalledTimes(1);
  });

  it('rejects a pending copy on deletion and never reuses a previous account’s original', async () => {
    const copy = () => readGalleryOriginal(captureAccountScope(), 'a', getGalleryImageFullUrl('a'));
    const pending = copy();
    removePreviewImages(['a']);
    await expect(pending).rejects.toThrow();
    const first = await copy();
    accountLifecycle.activate('owner');
    expect(await copy()).not.toBe(first);
    expect(request).toHaveBeenCalledTimes(3);
  });

  it('revokes displayed originals and rejects late bodies even on a same-account login', async () => {
    const revoke = vi.spyOn(URL, 'revokeObjectURL');
    const first = await load('a');
    const original = first.getSnapshot();
    const response = image();
    const body = deferred<Blob>();
    const started = deferred<void>();
    vi.spyOn(response, 'blob').mockImplementation(() => {
      started.resolve();
      return body.promise;
    });
    request.mockResolvedValueOnce(response);
    const late = read('b');
    late.subscribe(vi.fn());
    await started.promise;
    const create = vi.spyOn(URL, 'createObjectURL');
    accountLifecycle.activate('owner');
    body.resolve(new Blob(['late'], { type: 'image/png' }));
    await body.promise;
    expect(create).not.toHaveBeenCalled();
    expect(revoke).toHaveBeenCalledWith(original);
    expect(first.getSnapshot()).toBeUndefined();
    expect(late.getSnapshot()).toBeUndefined();
    expect((await load('a')).getSnapshot()).not.toBe(original);
  });

  it('hands off a pending neighbor and retries failed requests and broken images while still observed', async () => {
    request.mockResolvedValueOnce(new Response(null, { status: 409 }));
    const failed = deferred<void>();
    read('a', true).subscribe(vi.fn());
    read('a').subscribe(failed.resolve);
    await failed.promise;
    expect(request).toHaveBeenCalledTimes(1);
    const corrupt = await load('a');
    corrupt.onError?.();
    await load('a');
    expect(request).toHaveBeenCalledTimes(3);
  });

  it('keeps originals through thumbnail regeneration and rollback, dropping only confirmed image deletions', async () => {
    const client = new QueryClient();
    const gone = { kind: 'image' as const, name: 'gone' };
    const locked = { kind: 'image' as const, name: 'locked' };
    const first = await load(gone.name);
    const second = await load(locked.name);
    const original = first.getSnapshot();
    const retained = second.getSnapshot();
    refreshGalleryThumbnails(captureAccountScope());
    const rollback = patchGalleryItemCaches(client, {
      kind: 'delete',
      result: { failed: [], succeeded: [gone, locked] },
    });
    rollback();
    expect(first.getSnapshot()).toBe(original);
    expect(second.getSnapshot()).toBe(retained);
    patchGalleryItemCaches(client, {
      confirmed: true,
      kind: 'delete',
      result: { failed: [locked], succeeded: [gone, { kind: 'video', name: locked.name }] },
    });
    expect(first.getSnapshot()).toBeUndefined();
    expect(read(gone.name).getSnapshot()).toBeUndefined();
    expect(read(locked.name).getSnapshot()).toBe(retained);
    expect(request).toHaveBeenCalledTimes(2);
  });

  it('evicts the oldest idle original without disturbing pinned or recently reused images', async () => {
    const pinned = await load('pinned');
    for (let index = 0; index < 32; index++) {
      (await load(String(index))).release();
    }
    (await load('0')).release();
    (await load('32')).release();
    await Promise.resolve();
    expect(read('1').getSnapshot()).toBeUndefined();
    expect(read('0').getSnapshot()).toMatch(/^blob:/);
    expect(pinned.getSnapshot()).toMatch(/^blob:/);
  });
});
