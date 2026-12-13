import type { WidgetViewProps } from '@workbench/widgetContracts';

import { Text } from '@chakra-ui/react';
import { StatusWidgetDetails } from '@platform/ui/StatusWidgetChip';
import { StatusWidgetChip } from '@workbench/widget-frame';
import { useWorkbenchSelector } from '@workbench/WorkbenchContext';
import { CircleXIcon, PlugZapIcon } from 'lucide-react';
import { useTranslation } from 'react-i18next';

export const ServerStatusWidgetView = ({ presentation }: WidgetViewProps) => {
  const { t } = useTranslation();
  const backendConnection = useWorkbenchSelector((snapshot) => snapshot.backendConnection);
  const isConnected = backendConnection.status === 'connected';
  const isDisconnected = backendConnection.status === 'disconnected';
  const label = isConnected
    ? t('widgets.serverStatus.connected')
    : isDisconnected
      ? t('widgets.serverStatus.disconnected')
      : t('widgets.serverStatus.connecting');

  if (presentation === 'tooltip') {
    return (
      <StatusWidgetDetails title={t('widgets.serverStatus.label')}>
        <Text>
          {backendConnection.error
            ? t('widgets.serverStatus.labelWithError', { error: backendConnection.error, label })
            : label}
        </Text>
      </StatusWidgetDetails>
    );
  }

  if (isDisconnected) {
    return (
      <StatusWidgetChip hiddenLabel={t('widgets.labels.serverStatus')} icon={CircleXIcon} tone="error">
        {label}
      </StatusWidgetChip>
    );
  }

  return (
    <StatusWidgetChip hiddenLabel={t('widgets.labels.serverStatus')} icon={PlugZapIcon}>
      {label}
    </StatusWidgetChip>
  );
};
