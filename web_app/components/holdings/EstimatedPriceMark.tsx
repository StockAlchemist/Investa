import { formatCalendarDate } from '../../lib/market_time';

/** The explanation behind an "est." mark, shared by every place that shows one. */
export function estimatedPriceNote(asOf: string): string {
    return `Estimated for ${formatCalendarDate(asOf)} from the retail fund that runs the same strategy, adjusted to the price of your last contribution.`;
}

/**
 * Marks a price the backend estimated rather than read from a published NAV.
 * Renders nothing for an ordinary holding.
 */
export default function EstimatedPriceMark({ asOf }: { asOf: unknown }) {
    if (typeof asOf !== 'string' || !asOf) return null;
    const note = estimatedPriceNote(asOf);
    return (
        <abbr title={note} aria-label={note} className="ml-1 text-[11px] font-normal text-muted-foreground no-underline cursor-help">
            est.
        </abbr>
    );
}
