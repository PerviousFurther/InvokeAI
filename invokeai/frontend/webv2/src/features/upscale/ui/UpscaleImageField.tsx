import type { GalleryItem } from '@features/gallery';
import type { GalleryMediaSlotValue } from '@features/gallery/mediaSlot';
import type { UpscaleWidgetValues } from '@features/upscale/core/types';

import { GalleryMediaSlot } from '@features/gallery/mediaSlot';
import { memo, useCallback, useMemo } from 'react';

import { areInputImagesEquivalent } from './upscaleComparators';

const DROP_ID = 'upscale-input-image';
const ACCEPT = ['image', 'video'] as const;

/** The Upscale widget's source media: pick from the gallery, drop from it, or upload. */
export const UpscaleImageField = memo(
  function UpscaleImageField({
    inputImage,
    inputVideo,
    onChange,
  }: {
    inputImage: UpscaleWidgetValues['inputImage'];
    inputVideo: UpscaleWidgetValues['inputVideo'];
    onChange: (patch: Partial<UpscaleWidgetValues>) => void;
  }) {
    const value = useMemo<GalleryMediaSlotValue | null>(
      () =>
        inputImage
          ? { height: inputImage.height, kind: 'image', name: inputImage.image_name, width: inputImage.width }
          : inputVideo
            ? { height: inputVideo.height, kind: 'video', name: inputVideo.video_name, width: inputVideo.width }
            : null,
      [inputImage, inputVideo]
    );
    const handleChange = useCallback(
      (item: GalleryItem | null) =>
        onChange(
          item?.kind === 'video'
            ? {
                inputImage: null,
                inputVideo: { height: item.height, video_name: item.name, width: item.width },
                mode: 'model-only',
                scale: 2,
              }
            : {
                inputVideo: null,
                inputImage: item ? { height: item.height, image_name: item.name, width: item.width } : null,
              }
        ),
      [onChange]
    );

    return <GalleryMediaSlot accept={ACCEPT} dropId={DROP_ID} value={value} onChange={handleChange} />;
  },
  (previous, next) =>
    previous.onChange === next.onChange &&
    previous.inputVideo === next.inputVideo &&
    areInputImagesEquivalent(previous.inputImage, next.inputImage)
);
