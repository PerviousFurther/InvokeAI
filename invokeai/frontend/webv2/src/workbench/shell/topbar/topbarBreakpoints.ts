const hideBelow = (px: number) => ({ [`@media (max-width: ${px - 1}px)`]: { display: 'none' } }) as const;

export const HIDE_BELOW_HINT_WIDTH = hideBelow(1440);

export const HIDE_BELOW_PROJECT_NAME_WIDTH = hideBelow(1024);

export const HIDE_BELOW_MOBILE_WIDTH = hideBelow(768);

export const PHONE_MEDIA = '@media (max-width: 479px)';
