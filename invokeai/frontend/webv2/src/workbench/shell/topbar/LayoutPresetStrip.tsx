import type { Project } from '@workbench/projectContracts';

import { Box, Icon, Menu, Portal, Text } from '@chakra-ui/react';
import { useExitPresence } from '@platform/react/useExitRetainedValue';
import { ScrollableMenuContent } from '@platform/ui/ScrollableMenuContent';
import { getPlacedWidgetTypeIds, graphWidgetSources } from '@workbench/graphWidgets';
import { preloadLayoutPresetWidgets } from '@workbench/layoutPresetActivation';
import { getOrderedLayoutPresets } from '@workbench/layoutPresetCollection';
import { getLayoutPresetLabel } from '@workbench/layoutPresets';
import { findLayoutPresetWorkingCopy, resolveSavedLayoutPreset } from '@workbench/layoutPresetSnapshots';
import { useActiveProjectSelector, useWorkbenchCommands, useWorkbenchSelector } from '@workbench/WorkbenchContext';
import {
  CheckIcon,
  ChevronRightIcon,
  PanelsTopLeftIcon,
  PlusIcon,
  RotateCcwIcon,
  SaveIcon,
  SettingsIcon,
} from 'lucide-react';
import { useCallback, useMemo, useState, type MouseEvent, type PointerEvent } from 'react';
import { useTranslation } from 'react-i18next';

import type { LayoutPresetDialogValue } from './layoutPresetDialogModel';

import { LayoutPresetDialog } from './LayoutPresetDialog';
import { resolveLayoutPresetIcon } from './layoutPresetIcons';
import { openLayoutPresetManager } from './layoutPresetManagerStore';
import { useActiveLayoutPresetId, useLayoutDrift, useUnsavedInactiveLayoutPresetIds } from './useLayoutDrift';

const SUBMENU_POSITIONING = { placement: 'right-start' } as const;

const selectSources = (project: Project) => {
  const placed = getPlacedWidgetTypeIds(project);
  return graphWidgetSources.filter((source) => placed.has(source.typeId));
};

export const SaveLayoutPresetDialog = ({ open, onClose }: { open: boolean; onClose: () => void }) => {
  const dialog = useExitPresence(open);
  return dialog.isMounted ? (
    <SaveLayoutPresetForm
      key={dialog.generation}
      open={dialog.isOpen}
      onClose={onClose}
      onExitComplete={dialog.release}
    />
  ) : null;
};

const SaveLayoutPresetForm = ({
  open,
  onClose,
  onExitComplete,
}: {
  open: boolean;
  onClose: () => void;
  onExitComplete: () => void;
}) => {
  const { t } = useTranslation();
  const { layout } = useWorkbenchCommands();
  const account = useWorkbenchSelector((snapshot) => snapshot.account);
  const preset = resolveSavedLayoutPreset(account, useActiveLayoutPresetId());
  const invocation = useActiveProjectSelector((project) => project.invocation);
  const sourceOptions = useActiveProjectSelector(selectSources);
  const route = useMemo(
    () => ({ destination: invocation.destination, sourceId: invocation.sourceId }),
    [invocation.destination, invocation.sourceId]
  );
  const submit = useCallback(
    ({ defaultRoute, iconId, name }: LayoutPresetDialogValue) =>
      layout.createPreset(
        `custom-layout-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
        name,
        iconId,
        defaultRoute
      ),
    [layout]
  );
  return (
    <LayoutPresetDialog
      defaultRoute={route}
      isOpen={open}
      name={`${getLayoutPresetLabel(preset, t)} copy`}
      sourceOptions={sourceOptions}
      submitLabel={t('topbar.presets.save')}
      title={t('topbar.presets.saveAs')}
      onClose={onClose}
      onExitComplete={onExitComplete}
      onSubmit={submit}
    />
  );
};

export const LayoutPresetMenu = ({ onSaveAs }: { onSaveAs: () => void }) => {
  const { t } = useTranslation();
  return (
    <Menu.Root lazyMount unmountOnExit positioning={SUBMENU_POSITIONING}>
      <Menu.TriggerItem>
        <Icon as={PanelsTopLeftIcon} boxSize="3.5" />
        <Menu.ItemText>{t('topbar.presets.list')}</Menu.ItemText>
        <Icon as={ChevronRightIcon} boxSize="3" ms="auto" />
      </Menu.TriggerItem>
      <Portal>
        <Menu.Positioner>
          <ScrollableMenuContent w="min(18rem, calc(100vw - 1rem))">
            <PresetItems onSaveAs={onSaveAs} />
          </ScrollableMenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

const PresetItems = ({ onSaveAs }: { onSaveAs: () => void }) => {
  const { t } = useTranslation();
  const { layout } = useWorkbenchCommands();
  const account = useWorkbenchSelector((snapshot) => snapshot.account);
  const copies = useActiveProjectSelector((project) => project.presetWorkingLayouts, Object.is);
  const locked = useActiveProjectSelector((project) => project.invocation.sourceLocked);
  const active = useActiveLayoutPresetId();
  const { hasDrifted } = useLayoutDrift();
  const inactive = useUnsavedInactiveLayoutPresetIds();
  const presets = useMemo(() => getOrderedLayoutPresets(account), [account]);
  const [pending, setPending] = useState<string | null>(null);
  const save = useCallback(() => layout.savePreset(active), [active, layout]);
  const revert = useCallback(() => layout.revertPreset(active), [active, layout]);
  const warm = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      const id = event.currentTarget.dataset.layoutPresetId;
      const preset = presets.find((candidate) => candidate.id === id);
      if (preset && preset.id !== active) {
        const snapshot = findLayoutPresetWorkingCopy(copies, preset.id);
        preloadLayoutPresetWidgets(snapshot ? { ...preset, snapshot } : preset);
      }
    },
    [active, presets, copies]
  );
  const select = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      const id = event.currentTarget.dataset.layoutPresetId;
      if (!id) {
        return;
      }
      if (id === active) {
        layout.cancelPresetActivation();
        setPending(null);
        return;
      }
      setPending(id);
      void layout.activatePreset(id).finally(() => setPending((current) => (current === id ? null : current)));
    },
    [layout, active]
  );
  return (
    <>
      {locked ? (
        <Text color="fg.muted" fontSize="sm" px="2" py="1">
          {t('topbar.presets.lockedSource')}
        </Text>
      ) : null}
      {[false, true].map((builtIn) => {
        const group = presets.filter((preset) => Boolean(preset.isBuiltIn) === builtIn);
        if (!group.length) {
          return null;
        }
        return (
          <Menu.RadioItemGroup key={String(builtIn)} value={pending ?? active}>
            <Menu.ItemGroupLabel>
              {t(builtIn ? 'topbar.presets.builtIn' : 'topbar.presets.customLayouts')}
            </Menu.ItemGroupLabel>
            {group.map((preset) => {
              const unsaved = preset.id === active ? hasDrifted : inactive.has(preset.id);
              const label = getLayoutPresetLabel(preset, t);
              return (
                <Menu.RadioItem
                  key={preset.id}
                  data-layout-preset-id={preset.id}
                  value={preset.id}
                  aria-label={label}
                  aria-description={unsaved ? t('topbar.presets.unsavedLayoutChanges') : undefined}
                  onPointerEnter={warm}
                  onClick={select}
                >
                  <Icon as={resolveLayoutPresetIcon(preset.iconId)} boxSize="3.5" />
                  <Menu.ItemText truncate>{label}</Menu.ItemText>
                  {unsaved ? <Box aria-hidden bg="fg" boxSize="1.5" borderRadius="full" /> : null}
                  <Menu.ItemIndicator ms="auto">
                    <CheckIcon size={14} />
                  </Menu.ItemIndicator>
                </Menu.RadioItem>
              );
            })}
          </Menu.RadioItemGroup>
        );
      })}
      <Menu.Separator />
      {hasDrifted ? (
        <>
          <Menu.Item value="save-preset" onClick={save}>
            <SaveIcon size={14} />
            {t('topbar.presets.saveChanges')}
          </Menu.Item>
          <Menu.Item value="revert-preset" onClick={revert}>
            <RotateCcwIcon size={14} />
            {t('topbar.presets.revert')}
          </Menu.Item>
        </>
      ) : null}
      <Menu.Item value="new-preset" onClick={onSaveAs}>
        <PlusIcon size={14} />
        {t('topbar.presets.saveAsTooltip')}
      </Menu.Item>
      <Menu.Item value="manage-presets" onClick={openLayoutPresetManager}>
        <SettingsIcon size={14} />
        {t('topbar.presets.manage')}
      </Menu.Item>
    </>
  );
};
