import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, expect, test, vi } from 'vitest';

import { AdvancedTab } from '../../components/settings/tabs/AdvancedTab';
import type { Settings } from '../../lib/api';

const updateSettings = vi.hoisted(() => vi.fn().mockResolvedValue({}));
vi.mock('../../lib/api', async (importOriginal) => ({
    ...(await importOriginal<object>()),
    updateSettings,
}));
vi.mock('../../context/AuthContext', () => ({ useAuth: () => ({ user: { username: 'tester' } }) }));
vi.mock('../../components/settings/ServersCard', () => ({ ServersCard: () => null }));

const MASKED = '\u2022'.repeat(8) + '1234';

beforeEach(() => {
    updateSettings.mockClear();
    render(
        <QueryClientProvider client={new QueryClient()}>
            <AdvancedTab
                settings={{ ibkr_token: MASKED, ibkr_query_id: '100' } as unknown as Settings}
                benchmarks={[]}
                onBenchmarksChange={() => {}}
            />
        </QueryClientProvider>,
    );
});
afterEach(cleanup);

const token = () => screen.getByPlaceholderText('Your IBKR Flex Token');
const save = () => fireEvent.click(screen.getByRole('button', { name: 'Save Credentials' }));

test('saving untouched IBKR fields posts nothing', () => {
    save();
    expect(updateSettings).not.toHaveBeenCalled();
    expect(screen.getByText('No IBKR changes to save.')).toBeInTheDocument();
});

test('only the edited IBKR field is posted', async () => {
    fireEvent.change(screen.getByPlaceholderText('e.g. 123456'), { target: { value: '200' } });
    save();
    await waitFor(() => expect(updateSettings).toHaveBeenCalledWith({ ibkr_query_id: '200' }));
});

test('a token typed onto the end of the masked preview is refused', () => {
    fireEvent.change(token(), { target: { value: MASKED + 'made-up' } });
    save();
    expect(updateSettings).not.toHaveBeenCalled();
    expect(screen.getByText(/Clear the token field/)).toBeInTheDocument();
});
