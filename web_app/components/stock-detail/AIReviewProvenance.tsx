import { CalendarDays, Cpu, Globe } from 'lucide-react';

import { Badge } from '../ui/badge';
import { formatCalendarDate } from '@/lib/market_time';
import type { StockAnalysisResponse } from '@/lib/api';

type Provenance = Pick<
    StockAnalysisResponse,
    'model' | 'model_label' | 'search_grounded' | 'generated_at'
>;

/**
 * Which Gemini model wrote an AI review, whether it searched the web, and the
 * market date it was written.
 *
 * A stored review is served for weeks and can come from any model that has ever
 * been in the chain, so the model shown can be months older than the current
 * default. A review written before models were recorded says so instead of
 * guessing.
 *
 * Each badge stays on one line (`whitespace-nowrap` in Badge); the row wraps
 * between badges, never inside one.
 */
export function AIReviewProvenance({ review }: { review: Provenance }) {
    const iconClass = 'w-3 h-3 mr-1 shrink-0';
    return (
        <div className="flex flex-wrap items-center gap-1.5" data-testid="ai-review-provenance">
            <Badge
                variant="outline"
                title={review.model ? `Model ID: ${review.model}` : 'Written before Investa recorded the model'}
            >
                <Cpu className={iconClass} aria-hidden />
                {review.model_label ?? 'Model not recorded'}
            </Badge>
            {review.search_grounded != null && (
                <Badge variant="outline">
                    <Globe className={iconClass} aria-hidden />
                    {review.search_grounded ? 'Web search' : 'No web search'}
                </Badge>
            )}
            {review.generated_at && (
                <Badge variant="outline" title="Date the review was written (US market date)">
                    <CalendarDays className={iconClass} aria-hidden />
                    {formatCalendarDate(review.generated_at)}
                </Badge>
            )}
        </div>
    );
}
