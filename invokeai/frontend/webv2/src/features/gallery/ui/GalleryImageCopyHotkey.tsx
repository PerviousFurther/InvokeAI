import { galleryImageItemToGalleryImage, type GalleryImageItem } from '@features/gallery/core/items';
import { canCopyImage } from '@platform/browser/clipboard';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useImperativeHandle, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import type { GalleryItemActions, GalleryWidgetRuntime } from './GalleryUiContext';

/** Mount only for a single saved image. Changing the selection keeps the binding and updates its target. */
export const GalleryImageCopyHotkey = ({
  actions,
  id,
  item,
  runtime,
}: {
  actions: GalleryItemActions;
  id: 'gallery.copyImage' | 'viewer.copyImage';
  item: GalleryImageItem;
  runtime: GalleryWidgetRuntime;
}) => {
  const { t } = useTranslation();
  const copy = useRef<(() => Promise<void>) | null>(null);
  useImperativeHandle(copy, () => () => actions.copyImage(galleryImageItemToGalleryImage(item)), [actions, item]);

  useMountEffect(() => {
    if (!canCopyImage()) {
      return;
    }
    const title = t('widgets.gallery.itemMenu.copyToClipboard');
    const unregister = runtime.commands.register({ handler: () => copy.current?.(), id, title });
    const unbind = runtime.hotkeys.register({ commandId: id, defaultKeys: ['mod+c'], id, ignoreRepeat: true, title });

    return () => {
      unbind();
      unregister();
    };
  });

  return null;
};
