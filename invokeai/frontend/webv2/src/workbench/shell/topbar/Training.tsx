import { addConcept, updateConcept } from '@features/generation/components';
import { flushGenerateDrafts } from '@features/generation/react';
import { isLoraModelConfig, normalizeGenerateWidgetValues } from '@features/generation/settings';
import { getModelsSnapshot } from '@features/models';
import { TrainingDialog } from '@features/training';
import { useWorkbenchFocus } from '@workbench/focusRegions';
import { revealOrOpenWorkbenchWidget } from '@workbench/useOpenWorkbenchWidget';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { useActiveProjectSelector, useWorkbenchCommands, useWorkbenchQueries } from '@workbench/WorkbenchContext';
import { useWorkbenchWidgetRegistry } from '@workbench/WorkbenchWidgetRegistryContext';
import { useCallback } from 'react';

export const Training = ({
  open,
  onClose,
  returnFocus,
}: {
  open: boolean;
  onClose: () => void;
  returnFocus: () => HTMLElement | null;
}) => {
  const { generation, widgets } = useWorkbenchCommands();
  const queries = useWorkbenchQueries();
  const focus = useWorkbenchFocus();
  const { getWidgetsForRegion } = useWorkbenchWidgetRegistry();
  const canApply = useActiveProjectSelector(
    (project) => (getProjectWidgetValues(project, 'generate').model as { base?: unknown } | null)?.base === 'sdxl'
  );
  const apply = useCallback(
    (key: string) => {
      const lora = getModelsSnapshot().modelsByKey.get(key);
      if (!isLoraModelConfig(lora)) {
        return;
      }
      flushGenerateDrafts();
      const project = queries.getSnapshot().activeProject;
      const settings = normalizeGenerateWidgetValues(getProjectWidgetValues(project, 'generate'));
      if (!settings || settings.model?.base !== 'sdxl') {
        return;
      }
      const loras = updateConcept(addConcept(settings.loras, lora, settings.model), key, { isEnabled: true });
      generation.patchSettings({ loras }, project.id);
      onClose();
      revealOrOpenWorkbenchWidget({ focus, getWidgetsForRegion, queries, widgets }, 'generate');
    },
    [queries, generation, onClose, focus, getWidgetsForRegion, widgets]
  );
  return <TrainingDialog open={open} onClose={onClose} returnFocus={returnFocus} canApply={canApply} onApply={apply} />;
};
