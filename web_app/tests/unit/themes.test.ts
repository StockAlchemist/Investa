import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { isDarkTheme, THEME_GROUND, THEME_NAMES } from '@/lib/theme';

const root = join(__dirname, '../..');
const globals = readFileSync(join(root, 'app/globals.css'), 'utf8');
const vault = readFileSync(join(root, 'app/vault.css'), 'utf8');
const swift = readFileSync(join(root, '../macos_app/Investa/App/Theme.swift'), 'utf8');

function block(css: string, selector: string): string {
    const start = css.indexOf(`${selector} {`);
    expect(start, selector).toBeGreaterThanOrEqual(0);
    return css.slice(start, css.indexOf('\n}', start));
}
const names = (css: string) => new Set([...css.matchAll(/^\s*(--[\w-]+):/gm)].map((m) => m[1]));
const hex = (css: string, token: string) =>
    new RegExp(`--${token}: [^;]+; /\\* #(\\w{6}) \\*/`).exec(css)?.[1];

function luminance(color: string): number {
    const [r, g, b] = [0, 2, 4].map((i) => {
        const c = parseInt(color.slice(i, i + 2), 16) / 255;
        return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
function contrast(a: string, b: string): number {
    const [lo, hi] = [luminance(a), luminance(b)].sort((x, y) => x - y);
    return (hi + 0.05) / (lo + 0.05);
}

describe('Vault themes', () => {
    it('knows which themes are dark', () => {
        expect(THEME_NAMES.filter(isDarkTheme)).toEqual(['dark', 'vault-dark']);
        expect(isDarkTheme(undefined)).toBe(false);
        expect(Object.keys(THEME_GROUND)).toEqual(THEME_NAMES);
    });

    it('applies every dark: utility and .dark rule to Vault Dark as well', () => {
        expect(globals).toContain('@variant dark (&:where(.dark, .dark *, .vault-dark, .vault-dark *));');
        // The token block is the only rule that is Ledger Dark's alone.
        expect([...globals.matchAll(/^\s*\.dark\b.*$/gm)].map((m) => m[0].trim())).toEqual(['.dark {']);
    });

    it.each(['.vault-light', '.vault-dark'])('%s sets every colour token Ledger Dark sets', (selector) => {
        const missing = [...names(block(globals, '  .dark'))].filter((n) => !names(block(vault, selector)).has(n));
        expect(missing.filter((n) => n !== '--shine')).toEqual([]);
        const charts = [...names(block(globals, '  :root'))].filter((n) => n.startsWith('--chart-'));
        expect(charts.filter((n) => !names(block(vault, selector)).has(n))).toEqual([]);
    });

    it.each(['.vault-light', '.vault-dark'])('%s keeps text at 4.5:1 or better', (selector) => {
        const css = block(vault, selector);
        const pairs = [
            ['foreground', 'card'], ['ink-2', 'card'], ['muted-foreground', 'card'],
            ['muted-foreground', 'background'], ['muted-foreground', 'muted'],
            ['primary', 'card'], ['primary', 'background'], ['primary-foreground', 'primary'],
            ['primary-ink', 'primary-tint'], ['up', 'up-tint'], ['down', 'down-tint'], ['warn-ink', 'warn-tint'],
        ];
        for (const [ink, ground] of pairs) {
            expect(contrast(hex(css, ink)!, hex(css, ground)!), `${ink} on ${ground}`).toBeGreaterThanOrEqual(4.5);
        }
    });

    it('matches the native apps colour for colour', () => {
        const twins: Record<string, string> = {
            paper: 'background', inset: 'muted', line: 'border', lineStrong: 'input', ink2: 'ink-2', ink3: 'muted-foreground',
            up: 'up', down: 'down', warn: 'warn-ink', upTint: 'up-tint', downTint: 'down-tint', warnTint: 'warn-tint',
            brand: 'primary', brandInk: 'primary-ink', brandTint: 'primary-tint', cardBg: 'card',
        };
        const light = block(vault, '.vault-light');
        const dark = block(vault, '.vault-dark');
        for (const [native, web] of Object.entries(twins)) {
            const m = new RegExp(`static let ${native} = Color\\.themed\\([^)]*vault: \\(0x(\\w{6}), 0x(\\w{6})\\)`).exec(swift);
            expect(m, native).not.toBeNull();
            expect([m![1], m![2]], native).toEqual([hex(light, web), hex(dark, web)]);
        }
        expect(THEME_GROUND['vault-light']).toBe(`#${hex(light, 'background')}`);
        expect(THEME_GROUND['vault-dark']).toBe(`#${hex(dark, 'background')}`);
    });
});
