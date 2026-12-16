'use client';

/* eslint-disable @next/next/no-img-element -- renders small dynamic stock/exchange favicon URLs; next/image gives no benefit here and would require remote-domain allowlisting */

import React, { useState, useEffect } from 'react';
import { useTheme } from 'next-themes';
import { cn } from '@/lib/utils';
import { fundIssuerLogo, isTalisFund } from '@/lib/fund_house';

interface StockIconProps {
    symbol: string;
    size?: number | string;
    className?: string;
    domain?: string | null;
}

export default function StockIcon({ symbol, size = 24, className, domain }: StockIconProps) {
    const [error, setError] = useState(false);
    const [sourceIndex, setSourceIndex] = useState(0);
    const { resolvedTheme } = useTheme();
    const [mounted, setMounted] = useState(false);

    useEffect(() => {
        // eslint-disable-next-line react-hooks/set-state-in-effect -- one-time mount flag for the SSR hydration guard
        setMounted(true);
    }, []);

    // Reset error state when symbol changes
    useEffect(() => {
        // eslint-disable-next-line react-hooks/set-state-in-effect -- intentionally resync local fallback state when the symbol prop changes
        setError(false);
        setSourceIndex(0);
    }, [symbol]);

    if (!symbol) return null;

    if (symbol === 'SET') {
        const effectiveSize = typeof size === 'number' ? size : 24; // Default to 24 if size is string for Image component
        return (
            <div
                className={cn(
                    "overflow-hidden rounded-full flex items-center justify-center",
                    mounted && resolvedTheme === 'dark' ? "bg-zinc-800" : "bg-zinc-100",
                    className
                )}
                style={{ width: effectiveSize, height: effectiveSize }}
            >
                <img
                    src="set-logo-v2.png"
                    alt="SET"
                    width={effectiveSize}
                    height={effectiveSize}
                    className="object-contain p-[2px]"
                />
            </div>
        );
    }

    if (symbol.includes('IBKR')) {
        const effectiveSize = typeof size === 'number' ? size : 24;
        return (
            <div
                className={cn(
                    "overflow-hidden rounded-full bg-[#D62930] flex items-center justify-center", // IBKR red background
                    className
                )}
                style={{ width: effectiveSize, height: effectiveSize }}
            >
                <img
                    src="/ibkr-logo.png"
                    alt="IBKR"
                    width={effectiveSize}
                    height={effectiveSize}
                    className="object-contain" // The logo itself might act as the full fill
                />
            </div>
        );
    }

    if (symbol.includes('WeBull')) {
        const effectiveSize = typeof size === 'number' ? size : 24;
        return (
            <div
                className={cn(
                    "overflow-hidden rounded-full flex items-center justify-center",
                    mounted && resolvedTheme === 'dark' ? "bg-zinc-800" : "bg-zinc-100",
                    className
                )}
                style={{ width: effectiveSize, height: effectiveSize }}
            >
                <img
                    src="/webull-logo.png"
                    alt="WeBull"
                    width={effectiveSize}
                    height={effectiveSize}
                    className="object-contain p-[2px]"
                />
            </div>
        );
    }


    if (symbol.startsWith('ES-')) {
        const effectiveSize = typeof size === 'number' ? size : 24;
        return (
            <div
                className={cn(
                    "overflow-hidden rounded-full bg-[#ED1C24] flex items-center justify-center",
                    className
                )}
                style={{ width: effectiveSize, height: effectiveSize }}
            >
                <img
                    src="/es-logo.png"
                    alt="ES"
                    width={effectiveSize}
                    height={effectiveSize}
                    className="object-contain"
                />
            </div>
        );
    }
    // Talis Asset Management funds: its "T" mark on a white circle.
    if (isTalisFund(symbol)) {
        const effectiveSize = typeof size === 'number' ? size : 24;
        return (
            <div
                className={cn(
                    "overflow-hidden rounded-full bg-white flex items-center justify-center",
                    className
                )}
                style={{ width: effectiveSize, height: effectiveSize }}
            >
                <img
                    src="/talis-logo.png"
                    alt="Talis"
                    width={effectiveSize}
                    height={effectiveSize}
                    className="object-contain p-[12%]"
                />
            </div>
        );
    }
    // Exchange-listed funds with no logo of their own: the issuer's mark.
    const issuerLogo = fundIssuerLogo(symbol);
    if (issuerLogo) {
        const effectiveSize = typeof size === 'number' ? size : 24;
        return (
            <div
                className={cn(
                    "overflow-hidden rounded-full bg-white flex items-center justify-center",
                    className
                )}
                style={{ width: effectiveSize, height: effectiveSize }}
            >
                <img
                    src={issuerLogo.src}
                    alt={issuerLogo.alt}
                    width={effectiveSize}
                    height={effectiveSize}
                    className="object-contain p-[12%]"
                />
            </div>
        );
    }
    if (symbol.startsWith('SCH')) {
        const effectiveSize = typeof size === 'number' ? size : 24;
        return (
            <div
                className={cn(
                    "overflow-hidden rounded-full flex items-center justify-center",
                    className
                )}
                style={{ width: effectiveSize, height: effectiveSize }}
            >
                <img
                    src="/schwab-logo.png"
                    alt="Schwab"
                    width={effectiveSize}
                    height={effectiveSize}
                    className="object-cover"
                />
            </div>
        );
    }
    if (symbol === '$CASH' || symbol.includes('Cash') || symbol.includes('฿CASH')) {
        const effectiveSize = typeof size === 'number' ? size : 24;
        
        // Extract currency symbol if formatted like "Cash (฿)" or "Cash ($)"
        const cashSymbolMatch = symbol.match(/Cash \((.+)\)/);
        const currencySymbol = cashSymbolMatch ? cashSymbolMatch[1] : (symbol.includes('$') ? '$' : (symbol.includes('฿') ? '฿' : null));
        
        const isTHB = currencySymbol === '฿' || symbol.includes('฿') || symbol.includes('THB');
        const isUSD = !isTHB && (currencySymbol === '$' || symbol.includes('$') || symbol === 'Cash');

        return (
            <div
                className={cn(
                    "overflow-hidden rounded-full flex items-center justify-center shrink-0",
                    mounted && resolvedTheme === 'dark' ? "bg-zinc-800" : "bg-zinc-100",
                    className
                )}
                style={{ width: effectiveSize, height: effectiveSize }}
            >
                {isUSD ? (
                    <img
                        src="cash_icon.png"
                        alt="CASH"
                        width={effectiveSize}
                        height={effectiveSize}
                        className="object-contain p-[2px]"
                    />
                ) : (
                    <span 
                        className="font-bold text-zinc-900 dark:text-zinc-100 flex items-center justify-center leading-none"
                        style={{ fontSize: effectiveSize * 0.55 }}
                    >
                        {currencySymbol || (isTHB ? '฿' : '$')}
                    </span>
                )}
            </div>
        );
    }
    // Brand mappings for improved domain lookup (same as in StockDetailModal originally)
    const brandMappings: Record<string, string> = {
        'GOOG': 'google.com',
        'GOOGL': 'google.com',
        'META': 'facebook.com',
        'BRK.B': 'berkshirehathaway.com',
        'BRK.A': 'berkshirehathaway.com',
        'PLTR': 'palantir.com',
    };

    const effectiveDomain = brandMappings[symbol] || domain;

    // Manual overrides for specific symbols to use local images
    const localOverrides: Record<string, string> = {
        'ABBV': (mounted && resolvedTheme === 'dark') ? 'abbv-dark.png' : 'abbv.png',
        'ACGL': 'acgl.png',
        'ADI': 'adi.png',
        'ADSK': 'adsk.png',
        'AIG': 'aig.png',
        'ALB': 'alb.png',
        'ALL': 'all.png',
        'AMP': 'amp.png',
        'AMZN': 'amzn.png',
        'ANET': 'anet.png',
        'APO': 'apo.png',
        'APP': 'app.png',
        'AAPL': (mounted && resolvedTheme === 'dark') ? 'aapl-dark.png' : 'aapl.png',
        'APH': 'aph.png',
        'APTV': 'aptv.png',
        'ARE': 'are.png',
        'ARES': 'ares.png',
        'ASML': 'asml.png',
        'ATO': 'ato.png',
        'AVB': 'avb.png',
        'AWK': 'awk.png',
        'AXON': 'axon.png',
        'BA': 'ba.png',
        'BAX': 'bax.png',
        'BLK': 'blk.png',
        'CBOE': 'cboe.png',
        'CDNS': 'cdns.png',
        'CEG': 'ceg.png',
        'CSX': 'csx.png',
        'CTAS': 'ctas.png',
        'DDOG': 'ddog.png',
        'DHI': 'dhi.png',
        'DIS': 'dis.png',
        'EXE': 'exe.png',
        'EXPE': 'expe.png',
        'FAST': 'fast.png',
        'GEN': 'gen.png',
        'HSY': 'hsy.png',
        'IBM': 'ibm.png',
        'INTC': 'intc.png',
        'JBL': 'jbl.png',
        'KR': 'kr.png',
        'LMT': 'lmt.png',
        'MRSH': 'mrsh.png',
        'NKE': 'nke.png',
        'NTAP': 'ntap.png',
        'ON': 'on.png',
        'PLTR': 'pltr.png',
        'PSKY': 'psky.png',
        'Q': 'q.png',
        'RCL': 'rcl.png',
        'REGN': 'regn.png',
        'SLB': 'slb.png',
        'SNDK': 'sndk.png',
        'SPGI': (mounted && resolvedTheme === 'dark') ? 'spgi-logo-dark.png' : 'spgi-logo.png',
        'STT': 'stt.png',
        'SW': 'sw.png',
        'UBER': 'uber.png',
        'ULTA': 'ulta.png',
        'UNH': 'unh.png',
        'V': 'v.png',
        'VRTX': 'vrtx.png',
        'WSM': 'wsm.png',
        'WYNN': 'wynn.png',
    };

    const isStandardTicker = /^[A-Za-z0-9]{1,6}$/.test(symbol) && !symbol.startsWith('SCB');

    const sources = [
        localOverrides[symbol],
        symbol.startsWith('SCB') ? 'scb-logo.png' : null,
        isStandardTicker ? `https://financialmodelingprep.com/image-stock/${symbol}.png` : null,
        effectiveDomain ? `https://logo.clearbit.com/${effectiveDomain}` : null,
        effectiveDomain ? `https://www.google.com/s2/favicons?domain=${effectiveDomain}&sz=128` : null,
    ].filter(Boolean) as string[];

    const handleError = () => {
        if (sourceIndex < sources.length - 1) {
            setSourceIndex(prev => prev + 1);
        } else {
            setError(true);
        }
    };

    const currentSource = sources[sourceIndex];

    const sizeStyle = typeof size === 'number' ? { width: size, height: size } : { width: size, height: size };

    // Generate a consistent color based on symbol
    const getInitialsColor = (str: string) => {
        const colors = [
            'bg-red-500', 'bg-orange-500', 'bg-amber-500', 'bg-yellow-500',
            'bg-lime-500', 'bg-green-500', 'bg-emerald-500', 'bg-teal-500',
            'bg-cyan-500', 'bg-sky-500', 'bg-blue-500', 'bg-indigo-500',
            'bg-violet-500', 'bg-purple-500', 'bg-fuchsia-500', 'bg-pink-500',
            'bg-red-500'
        ];
        let hash = 0;
        for (let i = 0; i < str.length; i++) {
            hash = str.charCodeAt(i) + ((hash << 5) - hash);
        }
        return colors[Math.abs(hash) % colors.length];
    };

    if (error || !currentSource) {
        return (
            <div
                className={cn(
                    "rounded-md flex items-center justify-center text-white font-bold uppercase shrink-0 overflow-hidden",
                    className,
                    // After className: callers such as WatchlistStar pass a
                    // bg-white tile for logos, which would otherwise win the
                    // merge and leave a white letter on a white square.
                    getInitialsColor(symbol)
                )}
                style={sizeStyle}
            >
                <span style={{ fontSize: typeof size === 'number' ? size * 0.5 : '0.7em' }}>
                    {symbol.slice(0, 1)}
                </span>
            </div>
        );
    }

    const isDarkIcon = ['SPGI'].includes(symbol) && mounted && resolvedTheme === 'dark';

    // Some icons are white/transparent and need a dark background even in light mode
    const isDark = mounted && resolvedTheme === 'dark';
    const forcedDarkBackgrounds = ['CBOE', 'SLB', 'UBER', 'ULTA', 'WSM', 'WYNN', 'NKE', 'ORCL', 'DOCU', 'DTM'];
    const needsDarkBg = forcedDarkBackgrounds.includes(symbol);

    const bgColor = currentSource === 'scb-logo.png'
        ? 'bg-[#4E2A84]'
        : (isDarkIcon || needsDarkBg
            ? 'bg-black'
            : (isDark ? 'bg-zinc-800' : (symbol === 'V' ? 'bg-white' : 'bg-zinc-100')));

    const pixelWidth = typeof size === 'number' ? size : undefined;
    const pixelHeight = typeof size === 'number' ? size : undefined;

    return (
        <img
            src={currentSource.startsWith('http') || currentSource.startsWith('/') ? currentSource : `/${currentSource}`}
            alt={symbol}
            width={pixelWidth}
            height={pixelHeight}
            className={cn("rounded-md object-contain shrink-0", className, bgColor)}
            style={sizeStyle}
            onError={handleError}
            loading="lazy"
        />
    );
}
