import React, { useRef, useState } from 'react';
import { useDialogFocus } from '../hooks/useDialogFocus';

interface PdfPasswordDialogProps {
    fileName: string;
    /** Why it is asking: the file is locked, or the last password was wrong. */
    message: string;
    isOpening: boolean;
    onSubmit: (password: string) => void;
    onCancel: () => void;
}

/** Asks for a locked statement's password. It is used once and never kept. */
export const PdfPasswordDialog: React.FC<PdfPasswordDialogProps> = ({
    fileName, message, isOpening, onSubmit, onCancel,
}) => {
    const [password, setPassword] = useState('');
    const dialog = useRef<HTMLDivElement>(null);
    useDialogFocus(dialog, true, onCancel);

    return (
        <div className="fixed inset-0 z-[200] flex items-center justify-center bg-black/40 p-4">
            <div
                ref={dialog}
                role="dialog"
                aria-modal="true"
                aria-labelledby="pdf-password-title"
                className="w-full max-w-md rounded-xl border border-border bg-card p-5 shadow-xl"
            >
            <form className="space-y-4" onSubmit={e => { e.preventDefault(); if (password) onSubmit(password); }}>
                <div className="space-y-1">
                    <h3 id="pdf-password-title" className="text-lg font-semibold text-foreground">Password needed</h3>
                    <p className="text-sm text-ink-2 break-words">{message} Enter the password for {fileName}.</p>
                </div>
                <input
                    type="password"
                    autoComplete="off"
                    aria-label="PDF password"
                    value={password}
                    onChange={e => setPassword(e.target.value)}
                    className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm text-foreground focus:outline-none focus:ring-2 focus:ring-primary"
                />
                <p className="text-xs text-ink-2">Investa uses it to open this file and doesn&apos;t save it.</p>
                <div className="flex justify-end gap-2">
                    <button type="button" onClick={onCancel} className="rounded-lg bg-secondary px-4 py-2 text-sm font-medium text-foreground">Cancel</button>
                    <button type="submit" disabled={!password || isOpening} className="rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">
                        {isOpening ? 'Opening…' : 'Open'}
                    </button>
                </div>
            </form>
            </div>
        </div>
    );
};
