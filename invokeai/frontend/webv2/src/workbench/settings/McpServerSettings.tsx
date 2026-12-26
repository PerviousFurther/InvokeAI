import type { SettingLayer } from '@platform/ui/settings/contracts';

import { HStack, Input, Spinner, Stack, Switch, Text } from '@chakra-ui/react';
import { useCapabilities } from '@features/identity';
import { refreshGenerationDevices, updateMcpEnabled, useGenerationDevices } from '@features/queue/devices';
import { canCopyText, copyText } from '@platform/browser/clipboard';
import { useMountEffect } from '@platform/react/useMountEffect';
import { buildApiUrl, getApiErrorMessage } from '@platform/transport/http';
import { Button } from '@platform/ui/Button';
import { SettingLayerIndicator } from '@platform/ui/settings/SettingLayerIndicator';
import { CheckIcon, CopyIcon } from 'lucide-react';
import { useCallback, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

/** Enabled differs from the built-in default (disabled); the switch itself is the way back. */
const CHANGED_LAYER: SettingLayer = { state: 'default' };
const COPIED_FEEDBACK_MS = 1500;

const getMcpEndpointUrl = (): string => new URL(buildApiUrl('/mcp'), window.location.origin).toString();

/** `mcp_enabled` is admin-only server configuration that takes effect immediately without restart. */
export const McpServerSettings = () => {
  const { t } = useTranslation();
  const { canManageAppConfig } = useCapabilities();
  const { loadState, mcpEnabled } = useGenerationDevices();
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [copyError, setCopyError] = useState<string | null>(null);
  const [retrying, setRetrying] = useState(false);

  const copyResetTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // A successful retry replaces the focused Retry button with the switch; focus follows onto it.
  const focusAfterRetryRef = useRef(false);

  useMountEffect(() => {
    void refreshGenerationDevices();
    return () => {
      if (copyResetTimerRef.current !== null) {
        clearTimeout(copyResetTimerRef.current);
      }
    };
  });

  const onRetry = useCallback(async () => {
    focusAfterRetryRef.current = true;
    setRetrying(true);
    await refreshGenerationDevices();
    setRetrying(false);
  }, []);

  const focusRestoredSwitch = useCallback((node: HTMLInputElement | null) => {
    if (node && focusAfterRetryRef.current) {
      focusAfterRetryRef.current = false;
      node.focus();
    }
  }, []);

  const onCheckedChange = useCallback(
    async (event: { checked: boolean | 'indeterminate' }) => {
      const next = event.checked === true;
      setSaving(true);
      setSaveError(null);
      try {
        await updateMcpEnabled(next);
      } catch (failure) {
        setSaveError(getApiErrorMessage(failure, t('settings.mcpServer.saveFailed')));
      } finally {
        setSaving(false);
      }
    },
    [t]
  );

  const endpointUrl = getMcpEndpointUrl();
  const canCopy = canCopyText();

  const onCopy = useCallback(() => {
    setCopyError(null);
    void copyText(endpointUrl)
      .then(() => {
        setCopied(true);
        if (copyResetTimerRef.current !== null) {
          clearTimeout(copyResetTimerRef.current);
        }
        copyResetTimerRef.current = setTimeout(() => setCopied(false), COPIED_FEEDBACK_MS);
      })
      .catch(() => {
        setCopied(false);
        setCopyError(t('settings.mcpServer.copyFailed'));
      });
  }, [endpointUrl, t]);

  // A retry keeps its own button (showing progress) mounted, so focus stays on it if the read fails again.
  if ((loadState === 'loading' || loadState === 'idle') && !retrying) {
    return <Spinner size="lg" />;
  }

  if (!canManageAppConfig) {
    return (
      <Text color="fg.muted" fontSize="md">
        {t('settings.mcpServer.adminOnly')}
      </Text>
    );
  }

  if (mcpEnabled === undefined) {
    return (
      <HStack gap="2">
        <Text color="fg.error" fontSize="md" role="alert">
          {t('settings.mcpServer.readFailed')}
        </Text>
        <Button loading={retrying} size="sm" variant="surface" onClick={onRetry}>
          {t('common.retry')}
        </Button>
      </HStack>
    );
  }

  return (
    <Stack gap="3">
      <Switch.Root
        alignItems="center"
        checked={mcpEnabled}
        disabled={saving}
        display="flex"
        gap="4"
        justifyContent="space-between"
        w="full"
        onCheckedChange={onCheckedChange}
      >
        <Stack gap="0.5">
          <HStack gap="2">
            <Switch.Label color="fg" fontSize="lg" fontWeight="500">
              {t('settings.mcpServer.enableLabel')}
            </Switch.Label>
            {mcpEnabled ? (
              <SettingLayerIndicator label={t('settings.mcpServer.modified')} layer={CHANGED_LAYER} />
            ) : null}
          </HStack>
          <Text color="fg.muted" fontSize="md">
            {t('settings.mcpServer.description')}
          </Text>
        </Stack>
        <Switch.HiddenInput ref={focusRestoredSwitch} />
        <Switch.Control>
          <Switch.Thumb />
        </Switch.Control>
      </Switch.Root>

      <HStack gap="2">
        <Input
          aria-label={t('settings.mcpServer.endpointLabel')}
          flex="1"
          fontFamily="mono"
          readOnly
          size="sm"
          value={endpointUrl}
        />
        <Button
          size="sm"
          unavailableReason={canCopy ? undefined : t('common.copyUnavailable')}
          variant="surface"
          onClick={onCopy}
        >
          {copied ? <CheckIcon /> : <CopyIcon />}
          {copied ? t('settings.mcpServer.copied') : t('common.copy')}
        </Button>
      </HStack>

      {saveError ? (
        <Text color="fg.error" fontSize="md" role="alert">
          {saveError}
        </Text>
      ) : null}
      {copyError ? (
        <Text color="fg.error" fontSize="md" role="alert">
          {copyError}
        </Text>
      ) : null}
    </Stack>
  );
};
