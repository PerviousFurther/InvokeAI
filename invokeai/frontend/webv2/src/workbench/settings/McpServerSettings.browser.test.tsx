import type { GenerationDevicesSnapshot } from '@features/queue/devices';

import { ChakraProvider } from '@chakra-ui/react';
import { buildApiUrl } from '@platform/transport/http';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  canCopyText: vi.fn(() => true),
  canManageAppConfig: true,
  copyText: vi.fn((_text: string) => Promise.resolve()),
  refreshGenerationDevices: vi.fn(() => Promise.resolve()),
  snapshot: null as GenerationDevicesSnapshot | null,
  updateMcpEnabled: vi.fn((_enabled: boolean) => Promise.resolve()),
}));

vi.mock('@features/identity', () => ({
  useCapabilities: () => ({ canManageAppConfig: mocks.canManageAppConfig }),
}));

vi.mock('@features/queue/devices', () => ({
  refreshGenerationDevices: () => mocks.refreshGenerationDevices(),
  updateMcpEnabled: (enabled: boolean) => mocks.updateMcpEnabled(enabled),
  useGenerationDevices: () => mocks.snapshot,
}));

vi.mock('@platform/browser/clipboard', () => ({
  canCopyText: () => mocks.canCopyText(),
  copyText: (text: string) => mocks.copyText(text),
}));

import { McpServerSettings } from './McpServerSettings';

const i18n = createInstance();
await i18n.use(initReactI18next).init({
  lng: 'en',
  resources: { en: { translation: await fetch('/locales/en.json').then((response) => response.json()) } },
});

let host: HTMLDivElement;
let root: Root;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const render = async (snapshot: Partial<GenerationDevicesSnapshot>): Promise<void> => {
  mocks.snapshot = {
    error: null,
    loadState: 'loaded',
    maxQueueHistory: null,
    mcpEnabled: false,
    options: [],
    setting: 'auto',
    ...snapshot,
  };

  await act(() => {
    root.render(
      <ChakraProvider value={system}>
        <I18nextProvider i18n={i18n}>
          <McpServerSettings />
        </I18nextProvider>
      </ChakraProvider>
    );
  });
};

const switchInput = () => host.querySelector<HTMLInputElement>('input[type="checkbox"]');
const endpointInput = () => host.querySelector<HTMLInputElement>('input[aria-label="MCP endpoint URL"]');
const button = (label: string) =>
  [...host.querySelectorAll('button')].find((candidate) => candidate.textContent?.includes(label))!;

beforeEach(() => {
  mocks.canCopyText.mockReset().mockReturnValue(true);
  mocks.canManageAppConfig = true;
  mocks.copyText.mockReset().mockResolvedValue(undefined);
  mocks.refreshGenerationDevices.mockClear();
  mocks.updateMcpEnabled.mockReset().mockResolvedValue(undefined);
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

describe('McpServerSettings', () => {
  it('toggles mcp_enabled and copies the resolved /mcp endpoint URL', async () => {
    await render({ mcpEnabled: false });

    const expectedUrl = new URL(buildApiUrl('/mcp'), window.location.origin).toString();
    expect(switchInput()?.checked).toBe(false);
    expect(endpointInput()?.value).toBe(expectedUrl);

    await act(() => switchInput()!.click());
    expect(mocks.updateMcpEnabled).toHaveBeenCalledWith(true);

    await act(() => button('Copy').click());
    expect(mocks.copyText).toHaveBeenCalledWith(expectedUrl);
    expect(host.textContent).toContain('Copied');
  });

  it('disables the copy button with an unavailable reason when clipboard access is unavailable', async () => {
    mocks.canCopyText.mockReturnValue(false);
    await render({ mcpEnabled: true });

    const copyButton = button('Copy');
    expect(copyButton.getAttribute('aria-disabled')).toBe('true');

    await act(() => copyButton.click());
    expect(mocks.copyText).not.toHaveBeenCalled();
  });

  it('shows an inline error when copying fails', async () => {
    mocks.copyText.mockRejectedValueOnce(new Error('clipboard denied'));
    await render({ mcpEnabled: true });

    await act(() => button('Copy').click());

    expect(host.querySelector('[role="alert"]')?.textContent).toContain('Could not copy the MCP endpoint URL.');
  });

  it('keeps the toggle usable when only the device listing failed', async () => {
    await render({ error: 'Failed to load generation devices', loadState: 'error', mcpEnabled: true });

    expect(switchInput()?.checked).toBe(true);

    await act(() => switchInput()!.click());
    expect(mocks.updateMcpEnabled).toHaveBeenCalledWith(false);
  });

  it('shows an admin-only notice to non-administrators', async () => {
    mocks.canManageAppConfig = false;
    await render({ mcpEnabled: undefined });

    expect(switchInput()).toBeNull();
    expect(host.textContent).toContain("Only an administrator can change the server's MCP setting.");
  });

  it('offers a retry when the setting is unreadable and restores focus to the switch', async () => {
    await render({ error: 'Failed to load generation devices', loadState: 'error', mcpEnabled: undefined });

    expect(switchInput()).toBeNull();
    expect(host.querySelector('[role="alert"]')?.textContent).toContain("Could not read the server's MCP setting.");

    mocks.refreshGenerationDevices.mockImplementationOnce(() => {
      mocks.snapshot = { ...mocks.snapshot!, error: null, loadState: 'loaded', mcpEnabled: true };
      return Promise.resolve();
    });
    const retry = button('Retry');
    retry.focus();
    await act(() => retry.click());
    await render({ mcpEnabled: mocks.snapshot!.mcpEnabled });

    expect(switchInput()?.checked).toBe(true);
    expect(document.activeElement).toBe(switchInput());
  });

  it('shows an inline error when saving fails', async () => {
    mocks.updateMcpEnabled.mockRejectedValueOnce(new Error('500 internal error'));
    await render({ mcpEnabled: false });

    await act(() => switchInput()!.click());

    expect(host.querySelector('[role="alert"]')?.textContent).toContain('500 internal error');
  });
});
