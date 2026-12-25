import { HStack, Text } from '@chakra-ui/react';
import { Group } from '@platform/ui/Group';
import { ROUTE_LABEL_KEYS } from '@workbench/invocation';
import { useTranslation } from 'react-i18next';

import { InvokeButton } from './InvokeButton';
import { IterationsField } from './IterationsField';
import { QueueCluster } from './QueueCluster';
import { HIDE_BELOW_MOBILE_WIDTH } from './topbarBreakpoints';
import { useInvocationState } from './useInvocationState';

export const InvocationCluster = () => {
  const { t } = useTranslation();
  const state = useInvocationState();

  return (
    <HStack flexShrink={0} gap="2" justify="end" ms="auto">
      {/* The button's description already names its route for assistive technology. */}
      <HStack aria-hidden css={HIDE_BELOW_MOBILE_WIDTH} gap="1.5">
        <Text color="fg.muted" fontSize="sm">
          {t('topbar.routing.source')}
        </Text>
        <Text fontWeight="600" fontSize="md">
          {t(ROUTE_LABEL_KEYS[state.invocation.sourceId])}
        </Text>
      </HStack>
      <Group attached>
        <IterationsField />
        <InvokeButton state={state} />
      </Group>
      <QueueCluster />
    </HStack>
  );
};
