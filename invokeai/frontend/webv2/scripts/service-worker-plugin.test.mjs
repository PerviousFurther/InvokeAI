import assert from 'node:assert/strict';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

import { serviceWorkerPlugin } from './service-worker-plugin.mjs';

test('media cache rejects private hits and only reuses explicitly public immutable responses', async () => {
  const origin = 'https://invoke.test';
  const request = new Request(`${origin}/api/v1/images/i/image.png/full`);
  const media = (value, policy) => new Response(value, { headers: { 'cache-control': policy } });
  const listeners = new Map();
  const entries = new Map([[request.url, media('other account', 'private, no-cache')]]);
  const cache = {
    delete: (key) => entries.delete(key.url),
    keys: () => [...entries.keys()],
    match: (key) => entries.get(key.url)?.clone(),
    put: (key, value) => Promise.resolve(entries.set(key.url, value)),
  };
  let network;
  const plugin = serviceWorkerPlugin({ projectRoot: process.cwd() });
  await plugin.generateBundle.call(
    {
      emitFile: ({ source }) =>
        runInNewContext(source, {
          URL,
          caches: { open: () => cache },
          fetch: () => network.clone(),
          self: {
            addEventListener: (type, handler) => listeners.set(type, handler),
            location: { origin },
            registration: { scope: origin },
          },
        }),
    },
    {},
    {}
  );
  const load = () =>
    new Promise((resolve) => {
      listeners.get('fetch')({ request, respondWith: resolve });
    });
  for (const policy of [
    'private, no-store',
    'private, no-cache',
    'public',
    'immutable',
    'public, immutable, private',
  ]) {
    network = media('current account', policy);
    assert.equal(await (await load()).text(), 'current account');
    assert.equal(entries.size, 0);
  }
  network = media('public image', 'public, max-age=31536000, immutable');
  assert.equal(await (await load()).text(), 'public image');
  network = undefined;
  assert.equal(await (await load()).text(), 'public image');
});
