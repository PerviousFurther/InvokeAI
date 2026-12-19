/** Issue actions set the open preference, but only the visible panel can change its Solo selection. */
export const openSoloSection = (section: HTMLElement | null | undefined): boolean => {
  if (!section?.matches('[data-solo][data-state="closed"]') || !section.getClientRects().length) {
    return false;
  }

  section.querySelector<HTMLElement>(':scope > [data-part="trigger"]')?.click();
  return true;
};
