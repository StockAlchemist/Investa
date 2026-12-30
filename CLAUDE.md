# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

Investa is a financial portfolio management system: a Next.js 16 / React 19 PWA (`web_app/`) on a single Python FastAPI backend (`src/`). A native SwiftUI macOS client (`macos_app/`) is in early development — it's a thin client of the same FastAPI backend (see `macos_app/README.md`).

> **Feature parity (required):** Investa has three clients — the **web app** (`web_app/`), the native **macOS app**, and the native **iOS/iPhone app** (macOS and iOS share the SwiftUI codebase in `macos_app/`). Any new user-facing function or feature MUST be implemented in **all three** (web, macOS, and iOS), not just one. Keep `web_app/lib/api.ts` and the SwiftUI API client in sync with the backend when adding endpoints.

## Running the App

```bash
# Full stack (backend on :8800, frontend on :3000)
./start_investa.sh

# Backend only
cd src && uvicorn server.main:app --reload --port 8800

# Frontend only
cd web_app && npm run dev
```

## Commands

### Python backend
```bash
pip install -r requirements.txt          # server/runtime deps
pip install -r requirements-dev.txt      # + pytest, ruff

pytest tests/                              # all tests
pytest tests/test_finutils.py -v          # single file
pytest tests/ -k "test_name" -v           # single test

ruff check src/                            # lint
ruff format src/                           # format
```

### Frontend (`web_app/`)
```bash
npm install
npm run dev          # dev server
npm run build        # production build
npm run lint         # ESLint
npm test             # Vitest unit tests (tests/unit/)
npm run test:e2e     # Playwright E2E tests (hermetic — backend mocked via page.route)
```

## Architecture

### Backend (`src/`)

The backend separates concerns across domain routers and core engine modules. Key files:

| File | Role |
|------|------|
| `server/main.py` | FastAPI app setup, lifespan, CORS, GZip & timing middleware |
| `server/api.py` | Top-level router aggregating domain routers under `server/routes/*` |
| `server/routes/*` | Domain REST routers (`portfolio`, `analytics`, `transactions`, `market`, `screener`, `watchlist`, `buffett_rank`, `strategies`, `settings`, `auth`, `admin`) |
| `server/portfolio_service.py` | Portfolio summary/history calculation engine, SWR caches, and background warmup |
| `portfolio_logic.py` | Core portfolio engine — positions, P&L, cash flows |
| `portfolio_history.py` | Historical performance and daily valuation series |
| `portfolio_valuation_kernels.py` | Numba JIT-accelerated portfolio valuation kernels |
| `portfolio_analyzer.py` | Performance metrics, returns, FIFO lots, drawdown |
| `market_data.py` | yfinance/Tiingo/FMP integration, bounded TTL caches, isolated worker pool |
| `market_db.py` | Persistent SQLite archive for daily/intraday OHLCV, FX, and corporate actions |
| `db_utils.py` | SQLite connection factory (`WAL` + `busy_timeout`), schema migrations, user/screener CRUD |
| `finutils.py` | Low-level financial math |
| `financial_ratios.py` | Twelve intrinsic-value models, the business-aware blend, financial ratios |
| `fund_proxy.py` | Thai feeder funds valued and reviewed through the ETF each holds: fund-to-ETF map and dated index earnings assumptions (refresh them within 180 days) |
| `server/refresh_worker.py` | Background tasks (price refresh, index quotes, Thai fund NAVs) |
| `server/ai_analyzer.py` | Per-stock Gemini AI analysis |
| `server/portfolio_ai_analyzer.py` | Whole-portfolio Gemini AI review and optimization analysis |
| `server/screener_service.py` | Market screener logic |
| `buffett_pipeline.py` | Buffett/value ranking of all US listed stocks (batch) |
| `edgar_provider.py` | SEC EDGAR XBRL fundamentals (~17y annual + quarterly history, tag fallback chains) |
| `ibkr_connector.py` | Interactive Brokers Flex Web Service sync |

Performance-critical valuation paths use **Numba JIT** (`@jit(nopython=True)`). Avoid breaking Numba-compatible code (no Python objects, use NumPy arrays).

### Frontend (`web_app/`)

Next.js App Router layout:
- `app/page.tsx` — Dashboard (main entry)
- `app/(auth)/` — Login/register pages
- `app/screener/` — Market screener
- `components/` — Modular React components and feature subdirectories (`dashboard/`, `holdings/`, `stock-detail/`, `transactions/`, `performance/`, `portfolio/`, `capital-gains/`, `income/`, `watchlist/`, `settings/`, `layout/`, `ui/`)
- `lib/api.ts` — Typed API client backed by OpenAPI types (`src/api/types.ts`)
- `context/` — Auth and theme React contexts

Data fetching uses **TanStack Query** (React Query). UI primitives come from **Radix UI** with **Tailwind CSS** styling. Charts use **Recharts**.

### Data & Storage

- `data/db/` — SQLite databases (user data, screener cache)
- `data/cache/` — Market data cache (yfinance responses)
- `data/config/` — `gui_config.json`, `manual_overrides.json`
- `data/users/` — Per-user storage

## Environment

Copy `.env` and populate:
```
GEMINI_API_KEY=...
FMP_API_KEY=...       # Financial Modeling Prep (optional)
IBKR_PORT=...         # Interactive Brokers (optional)
AUTH_SECRET_KEY=...   # JWT signing key (optional; auto-generated to data/config/auth_secret.key if unset)
CORS_ALLOW_ORIGINS=... # Extra CORS origins, comma-separated (local/LAN/own tailnet covered by default; a Cloud Run frontend goes here)
INVESTA_TAILNET=...    # Your tailnet, e.g. tail1234.ts.net (optional; read from the tailscale CLI, else any *.ts.net is allowed)
INVESTA_LOG_LEVEL=...  # Application log level (default WARNING; set INFO/DEBUG when debugging)
INVESTA_PORT=...       # Backend port (default 8800; 8000 is left to Tuva's daemon on the server Mac)
INVESTA_WEBHOOK_SECRET=... # Enables POST /webhook/refresh (optional; the webhook is off while unset)
```

## Key Conventions

- **Time is always market-local (required)**: every date and time Investa computes or displays belongs to the market it describes — **never** the server's timezone and **never** the viewer's device timezone. Investa runs on a Bangkok (UTC+7) clock, which is up to a day ahead of the US markets, so `date.today()`, `new Date()`, and `Calendar.current` are all wrong for anything a user reads as a market date or as "days from now".
  - Backend: use `utils_time.get_est_today()` / `get_est_now()` for the app-wide market clock, or `server/calendar_events.market_today(info)` / `market_timezone(info)` for a symbol's own exchange (from Yahoo's `exchangeTimezoneName`, default `America/New_York`).
  - Any API field holding a market date should ship the zone it was reckoned in (`market_timezone`) so clients agree with the backend.
  - Web: `lib/market_time.ts` (`marketToday`, `marketDayDiff`, `formatCalendarDate`). SwiftUI: `App/MarketTime.swift`. Date-only strings are calendar days, not instants — format them pinned to UTC so they don't slide a day for viewers west of UTC.
- **Python**: Ruff for linting/formatting; type hints used throughout via Pydantic models.
- **TypeScript**: Strict mode; `lib/api.ts` mirrors backend Pydantic models — keep them in sync when changing API contracts.
- **Database migrations**: Run in isolation via scripts in `scripts/`; never modify the schema directly against a live DB.
- **Never commit a SQLite file without checkpointing it (required)**: the databases in the `data/` submodule run in WAL mode, so recent writes live in a `*-wal` sidecar that `.gitignore` excludes. Committing the `.db` alone stores a stale page image and silently drops them — the commit looks deliberate and passes review. Stop the backend, then let `data/hooks/pre-commit` drain the log (`sh hooks/install.sh` once per clone, on **every** machine that commits). It refuses when the app still holds the log or `integrity_check` fails. `data/hooks/README.md` has the history: four commits on 15–16 Sep 2026, one of which stranded eight dividend rows outside the book.
  - The corollary bites during a **pull**: `*-wal` is untracked, so a checkout replaces `portfolio.db` and leaves the old sidecar beside it. SQLite then applies a log belonging to a different image and the file reads as `malformed` when it is fine. Move the `-wal`/`-shm` aside (don't delete — they may hold the only copy of recent writes) and re-check.
- **Numba**: JIT-compiled functions in `financial_ratios.py` and `portfolio_logic.py` must use NumPy-compatible code only.
- **Multi-user**: The backend supports per-user data isolation; user context flows through FastAPI dependencies in `server/dependencies.py`.
- **Dates read `DD MMM YYYY` (required)**: every date Investa shows a user is `05 Aug 2026` — zero-padded day, abbreviated month, four-digit year, in that order, on every client. Never the raw ISO string the API ships (`2026-08-05`), and never a locale-ordered style: `dateStyle: .medium` / `toLocaleDateString()` renders `Aug 5, 2026` for one reader and `05/08/2026` for another, so the same lot changes shape depending on who is holding the phone and no two clients agree.
  - SwiftUI: `MarketTime.formatted(_:)` for an ISO string or a `calendarDay` `Date`. Web: `formatCalendarDate(iso)`. Both are also the market-clock helpers, so using them satisfies the timezone rule above at the same time.
  - Where a full date will not fit — a chart axis, a dense row — drop the **year**, not the order: `MarketTime.shortDay` / `formatCalendarDayMonth` give `05 Aug`, never `Aug 5`. A quarter with no day of its own stays `MMM yyyy` (`Mar 2026`).
  - Month names stay localized; only the order and the zero-padding are fixed. The padding is what lets a column of dates line up.
  - **The usual failure is not a wrong style — it is the API string reaching the screen untouched.** `title: p.date`, `{item.Date}`, `{(tx.Date || '').split('T')[0]}` all compile, read as deliberate, and print `2026-03-20`. Chart **tooltip titles** are the commonest hiding place, because the axis beside them *is* formatted and the title is not; then table cells, KPI sub-labels, and `confirm()` text. The other half is a date hand-rolled from the ISO parts — `03/20` reads as 3 April to half the world, and `Mar '26` is not the notation either.
  - Grep a screen before shipping it: Swift `ChartTooltipContent(title:`, `Text(…date…)`, `\(…\.date)`, `.prefix(10)`; web `{….Date}`, `.slice(0, 10)`, `.split('T')[0]` inside JSX. A hit that is not a sort key, a dedup key, a filter bound or a form value is a bug.
  - This governs **display**. `yyyy-MM-dd` remains the wire and storage format — parsers, request payloads and sort keys keep it, and a `Table` column may sort on the ISO value while showing the notation.
- **Years are always Gregorian (required)**: every year Investa prints, writes or compares is the Gregorian one — `2018`, never `2561`. The reader's device is not a safe default: a phone or browser set to a Thai region reckons in the Buddhist era, so a formatter that inherits it dates an August 2018 session to `Thu, 23 Aug 2561` — a year no exchange, filing or trade confirmation has ever used. Same principle as the timezone rule above: a date belongs to the market, not to the device holding it.
  - SwiftUI: build every display formatter with `MarketTime.formatter(_:timeZone:)`, never a bare `DateFormatter()`. Setting `.calendar` on its own is **not** enough — a formatter takes its calendar from its locale, so the calendar has to be baked into the locale, which is what `MarketTime.displayLocale` does (month names stay in the reader's language; only the era changes). Reach for `MarketTime.localCalendar` instead of `Calendar.current` anywhere a year is read or compared, and hang `.gregorianCalendar()` on every `DatePicker` — it pins the locale as well as the calendar, because a picker reads its era from the locale's own calendar.
  - Web: pass `calendar: 'gregory'` in every `toLocale*` / `Intl.DateTimeFormat` options object that renders a year. `formatCalendarDate` and `formatCalendarDayMonth` already do; a chart tooltip or axis formatting a `Date` by hand is where this gets forgotten.
  - **Not only a display rule.** A `yyyy-MM-dd` string built on the device calendar posts `2569-08-25` to the backend and stores a trade 543 years out, and `Calendar.current.component(.year)` answers 2569 and then matches no year the API ever ships. Wire strings go through `MarketTime.isoFormatter()`.
  - The Python backend needs nothing here — `datetime` is proleptic Gregorian. The era can only ever enter through a client.
- **No truncated and no wrapped data text (required)**: a label, figure, date, ticker, account or badge inside a row, tile or table cell must render **on one line, in full**. An ellipsis is a bug, not a fallback: a truncated figure is a different number (`+$69,342.63 (137.94…`), a truncated identifier no longer identifies anything (`IBKR AT…`, `SCBRMS&P50` / `0`), and a value that wraps to two lines breaks its own row and the alignment of every row beside it.
  - Fix the **content** before the type size. Two items per line at most — a label on the left, one figure on the right; a third belongs on its own line. Drop cents from figures in a list (`Fmt.currencyWhole`), drop trailing zeros from share counts (`Fmt.shares`), write dates (`MarketTime.shortDay` / `MarketTime.formatted`) instead of ISO strings, and abbreviate badges (`LT`/`ST`, not `Long-Term`/`Short-Term`). `LotDetailRow` is the worked example.
  - Then guarantee it: `.lineLimit(1)` **with** `.minimumScaleFactor(…)`, applied to the enclosing stack so a figure added later cannot opt out. `lineLimit(1)` on its own still truncates — it converts a wrap into an ellipsis, which is the worse of the two.
  - **A chart axis label is data text too, and needs `.fixedSize()`** (SwiftUI). Charts proposes each `AxisValueLabel` the width of its own tick slot, not the width of the string, so a label ellipsises even on a wide chart: `Jun 2…` for five consecutive quarters is five identical labels, and `200….` is not a number. `lineLimit`/`minimumScaleFactor` do not help — the label is not too long, it is being offered too little — so pin the size and let the axis reserve the room. Recharts drops colliding ticks instead of clipping them, so the web has no twin of this.
  - Budget for the reader's type size, not yours. These rules exist because a layout that fits at the default Dynamic Type size ellipsises at an accessibility size, where every string is ~1.4× wider.
  - **This governs data, not prose.** An explanatory footnote, a news summary, an AI paragraph or a card's caption is meant to wrap: give it `.fixedSize(horizontal: false, vertical: true)` so it takes the height it needs, and never `lineLimit(1)`, which would clip a sentence mid-word.
- **Cards in a row share one height and one width (required)**: any set of cards laid out side by side — a `LazyVGrid`, a `KpiRow`, an `HStack` of tiles, a CSS grid — must render as one rectangle per row, not a ragged edge. A grid row is only as tall as its tallest cell, so a tile that sizes to its own content leaves its neighbours short the moment one of them carries a two-line label or an extra sub-value.
  - SwiftUI: apply `.gridTile()` (`macos_app/Investa/Views/GridTile.swift`) to the tile's content, before its padding and background, so the background fills the height the row already has. Content stays pinned top-leading; a value centred in whatever height its neighbour happened to need drifts row by row. Not for a card alone in a `VStack` — it has no row height to match and would stretch to whatever it is offered.
  - Web: the equivalent is `items-stretch` on the row plus `h-full` on the card (grid children stretch by default — don't undo it with `items-start`).
  - Cards stacked *vertically* on a page share a width the same way: give every card `frame(maxWidth: .infinity)` so none of them hugs its content and reads as a different card.
- **A card must never demand more width than it is offered (required)**: `fixedSize(horizontal:)`, a pinned `frame(width:)` on incompressible content, or a `Text` with no `lineLimit` (a single unbreakable word can neither wrap nor shrink) all turn "prefers more room" into "demands more room". Investa's full-page SwiftUI screens put the header, tab strip and every card inside one vertical `ScrollView`, which takes its width from its widest descendant and re-proposes that width to everything in it — so one over-wide tile shifts the entire page off the right edge and leaves every horizontal scroller's trailing end where no gesture reaches. Let text compress (`lineLimit(1)` + `minimumScaleFactor`) or move to its own line (`ViewThatFits`). Width-driven layouts must also default to their *narrow* shape until measured (`prefersStackedLayout`), or the wide shape's own demand inflates the container and the measurement latches on it — see `macos_app/Investa/Views/WidthReader.swift`.
- **Ledger design language (required)**: one visual system on all three clients — warm paper ground, white cards with a 1px hairline rule, near-black ink, and **one** cobalt accent for things you act on. Colour carries meaning only: gain (`up`), loss (`down`), caution (`warn`), accent (`primary`/`brand`); never a gradient wash, glow, tinted shadow or top accent stripe.
  - Tokens live in `web_app/app/globals.css` (`:root` / `.dark`) and `macos_app/Investa/App/Theme.swift` (`Color.paper`, `.inset`, `.line`, `.ink2`, `.ink3`, `.up`, `.down`, `.warn`, `.brand`, chart series `.plum`, `.dataTeal`, `.ochre`, `.periwinkle`). Change a colour in both.
  - Web: the stock Tailwind palette is **aliased onto Ledger ramps** in `globals.css` (slate/gray/zinc → warm neutral, indigo/blue → cobalt, emerald/green → gain, rose/red → loss, amber/orange → caution, violet/purple/pink → plum, teal/cyan → teal, sky → periwinkle), so a stray `text-emerald-600` still lands on the system. New code uses the semantic tokens (`text-up`, `bg-primary`, `text-ink-2`, `bg-up-tint`). SwiftUI can't alias system colours: use the Ledger names, never `.green`/`.red`/`.orange`/`.indigo`.
  - Type: Instrument Serif (`font-display` / `.page-title` on web; `AppFont.display(size:)` natively, bundled in `Resources/Fonts`) for page titles and names only — **never for figures**: it is condensed, and its "1" is barely wider than a comma, so `$1,962,779.83` reads as a smear. Every number, the hero figure included, is Geist (web) / SF Pro (native), semibold where it leads, with tabular digits.
  - Shared shapes: `.segmented` (web) / `Color.segmentOn` on a `Color.inset` track (native) for every segmented picker — the chosen segment raised in white with ink text, never filled solid cobalt; `.select-trigger` + `.menu-panel` / `.menu-item` for dropdowns (selection marked with a check, not a filled row); `.section-label` / `SectionLabel` (11pt semibold caps) for overlines; KPI tile labels are sentence case; table headers are sentence case.
  - **Vault themes**: Settings ▸ Appearance also offers Vault Light and Vault Dark, the design of the Networth app (green ink on warm paper, brass accent, New York for titles). A new token or colour needs all four values: `globals.css` for Ledger, `web_app/app/vault.css` for Vault, and `Color.themed(light, dark, vault: (light, dark))` in `Theme.swift`; `web_app/tests/unit/themes.test.ts` holds web and native together.
    - Never write a chart hex in a component: use `var(--chart-…)` / `SERIES_COLORS` on the web and `Color.chart…` natively. A label on a solid coloured fill is `--chart-tile-ink` / `Color.chartTileInk` (`Color.onBrand` on the accent), not white: Vault's dark colours are light. Native prominent buttons use `.buttonStyle(.prominent)`.
    - Ask `useIsDark()` / `isDarkTheme()` (`lib/theme.ts`) whether the theme is dark, never `theme === 'dark'`; in CSS write `:is(.dark, .vault-dark)`.
    - The one exception to "never a serif for figures": in Vault the dashboard's hero figure is New York (`.hero-figure`, `AppFont.heroFigure(size:)`), whose digits are full width.
  - The design reference is the "Investa Redesign" canvas artifact.
- **UI**: The primary UI is the web app (`web_app/components/*.tsx`); e.g. the transaction form is `web_app/components/TransactionModal.tsx`. There is no longer a desktop/Qt UI. A native SwiftUI macOS client lives in `macos_app/` (SwiftUI + MVVM, async URLSession, generated via XcodeGen from `macos_app/project.yml`); it consumes the same FastAPI endpoints as the web app and mirrors `web_app/lib/api.ts`.
