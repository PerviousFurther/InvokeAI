import { Icon } from '@chakra-ui/react';
import { ChevronDownIcon } from 'lucide-react';

import { PHONE_MEDIA } from './topbarBreakpoints';

// The tooltip also sets data-expanded on focus. Only the menu controls aria-expanded.
const CHEVRON_CSS = { '.group[aria-expanded=true] &': { color: 'fg' }, _groupHover: { color: 'fg' } } as const;
const INLINE_CHEVRON_CSS = { ...CHEVRON_CSS, [PHONE_MEDIA]: { display: 'none' } } as const;

interface TopbarMenuChevronProps {
  /** Take the trigger button's own icon size, for a chevron that is the trigger's only glyph. */
  fillTrigger?: boolean;
}

/** The trigger's dropdown chevron; it brightens with its trigger, which must carry `className="group"`. */
export const TopbarMenuChevron = ({ fillTrigger = false }: TopbarMenuChevronProps) => (
  <Icon
    as={ChevronDownIcon}
    boxSize={fillTrigger ? undefined : '3'}
    css={fillTrigger ? CHEVRON_CSS : INLINE_CHEVRON_CSS}
    color="fg.subtle"
    flexShrink={0}
    transition="color var(--wb-motion-duration-fast) ease"
  />
);
