import { useTheme } from 'next-themes';

/**
 * The themes a reader can choose. Ledger's pair keeps the plain names it has
 * always been stored under; Vault's pair is `app/vault.css`. The names double
 * as the class next-themes puts on <html>.
 */
export const THEME_NAMES = ['light', 'dark', 'vault-light', 'vault-dark'];

/** `resolvedTheme === 'dark'` stopped being the question when a second dark
 *  theme arrived. Ask this instead, or the new one is drawn as light. */
export function isDarkTheme(theme: string | undefined): boolean {
    return theme === 'dark' || theme === 'vault-dark';
}

/** Whether the theme on screen is a dark one. False until next-themes has read
 *  the stored choice, so guard with a mounted flag where that would flash. */
export function useIsDark(): boolean {
    return isDarkTheme(useTheme().resolvedTheme);
}

/** Ground colour per theme, for the browser's own bars. Same as --background. */
export const THEME_GROUND: Record<string, string> = {
    light: '#F5F4EF',
    dark: '#0F1013',
    'vault-light': '#F4F1EA',
    'vault-dark': '#0D1210',
};
