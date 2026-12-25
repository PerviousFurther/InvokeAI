import type { ModelConfig } from '@features/models';
import type { ChangeEvent, MouseEvent } from 'react';

import { HStack, Input, Popover, Portal, Stack, Text } from '@chakra-ui/react';
import { captureVideoPreset, resolveVideoPreset } from '@features/video/core/presets';
import { normalizeVideoWidgetValues } from '@features/video/core/settings';
import { syncVideoWidgetValuesWithModels } from '@features/video/core/widgetValues';
import { flushWorkbenchDrafts } from '@platform/react/draftRegistry';
import { Button, IconButton } from '@platform/ui/Button';
import { PopoverContent } from '@platform/ui/Popover';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { BookmarkIcon, Trash2Icon } from 'lucide-react';
import { useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { VideoUiAdapter } from './VideoUiContext';

import { useVideoUiActions } from './VideoUiContext';

type Presets = NonNullable<VideoUiAdapter['presets']>;
const POSITION = { placement: 'bottom-end' } as const;

export const VideoPresetsPopover = ({
  presets,
  models,
  canSave,
  modelsLoaded,
}: {
  presets: Presets;
  models: readonly ModelConfig[];
  canSave: boolean;
  modelsLoaded: boolean;
}) => {
  const { t } = useTranslation();
  const { patchValues, readValues, notifications, reportError } = useVideoUiActions();
  const ids = useTooltipTriggerIds();
  const [open, setOpen] = useState(false);
  const [label, setLabel] = useState('');
  const [deleting, setDeleting] = useState<string | null>(null);
  const title = t('widgets.generate.presets');
  const name = label.trim();
  const onNameChange = useCallback((event: ChangeEvent<HTMLInputElement>) => setLabel(event.currentTarget.value), []);
  const onOpenChange = useCallback((event: { open: boolean }) => {
    setOpen(event.open);
    setDeleting(null);
    setLabel('');
  }, []);
  const save = useCallback(() => {
    flushWorkbenchDrafts();
    const raw = normalizeVideoWidgetValues(readValues());
    const current = raw && syncVideoWidgetValuesWithModels(raw, models);
    if (current?.model && canSave && name) {
      presets.save(name, captureVideoPreset(current));
      setLabel('');
    }
  }, [canSave, models, name, presets, readValues]);
  const remove = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => {
      const id = event.currentTarget.value;
      if (deleting === id) {
        presets.remove(id);
        setDeleting(null);
      } else {
        setDeleting(id);
      }
    },
    [deleting, presets]
  );
  const select = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => {
      const item = presets.items.find((candidate) => candidate.id === event.currentTarget.value);
      if (!item) {
        return;
      }
      flushWorkbenchDrafts();
      let applied = false;
      patchValues((current) => {
        const next = resolveVideoPreset(item.values, syncVideoWidgetValuesWithModels(current, models), models);
        applied = Boolean(next);
        return next ?? {};
      });
      if (applied) {
        setOpen(false);
        notifications.info(t('widgets.generate.presetApplied', { name: item.label }));
      } else {
        reportError(t('widgets.video.presetIncompatible'));
      }
    },
    [models, notifications, patchValues, presets, reportError, t]
  );
  return (
    <Popover.Root ids={ids} lazyMount unmountOnExit open={open} positioning={POSITION} onOpenChange={onOpenChange}>
      <Tooltip content={title} ids={ids}>
        <Popover.Trigger asChild>
          <IconButton aria-label={title} variant="ghost" size="sm">
            <BookmarkIcon />
          </IconButton>
        </Popover.Trigger>
      </Tooltip>
      <Portal>
        <Popover.Positioner>
          <PopoverContent w="21rem" maxW="calc(100vw - 1rem)">
            <Popover.Body p="3">
              <Stack gap="2">
                <Popover.Title>{title}</Popover.Title>
                <Text color="fg.muted" fontSize="sm">
                  {t('widgets.video.presetHelp')}
                </Text>
                <HStack>
                  <Input
                    size="sm"
                    maxLength={80}
                    aria-label={t('widgets.generate.presetName')}
                    placeholder={t('widgets.generate.presetName')}
                    value={label}
                    onChange={onNameChange}
                  />
                  <Button size="sm" disabled={!canSave || !name} onClick={save}>
                    {t('widgets.generate.savePresetAction')}
                  </Button>
                </HStack>
                <Stack maxH="40vh" overflowY="auto" gap="1">
                  {open &&
                    presets.items.map((item) => {
                      const deleteLabel = t('widgets.generate.deletePresetNamed', { name: item.label });
                      return (
                        <HStack key={item.id}>
                          <Button
                            variant="ghost"
                            h="auto"
                            py="1"
                            flex="1"
                            minW="0"
                            justifyContent="start"
                            disabled={!modelsLoaded}
                            value={item.id}
                            onClick={select}
                          >
                            <Stack gap="0" minW="0" textAlign="start">
                              <Text truncate>{item.label}</Text>
                              <Text truncate color="fg.muted" fontSize="sm">
                                {typeof item.values.modelName === 'string' ? item.values.modelName : ''}
                              </Text>
                            </Stack>
                          </Button>
                          {deleting === item.id ? (
                            <Button size="sm" colorPalette="red" value={item.id} onClick={remove}>
                              {t('common.delete')}
                            </Button>
                          ) : (
                            <IconButton
                              size="sm"
                              variant="ghost"
                              aria-label={deleteLabel}
                              tooltip={deleteLabel}
                              value={item.id}
                              onClick={remove}
                            >
                              <Trash2Icon />
                            </IconButton>
                          )}
                        </HStack>
                      );
                    })}
                </Stack>
              </Stack>
            </Popover.Body>
          </PopoverContent>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
};
