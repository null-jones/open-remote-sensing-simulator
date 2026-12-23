/** The data ORSS uses, as the Studio sees it: what each set is for, sizes and failures. */
import { api, unwrap, type Schema } from '../api/client';
import { POLL } from '../lib/poll';

export type Item = Schema<'DataItem'>;
export type Listing = Schema<'DataListing'>;
export type Provides = 'spectra' | 'sun' | 'gas';

/** What each set of the catalogue is for. The one place that knows the names. */
const PROVIDES: Record<string, Provides> = {
  openspeclib: 'spectra',
  solar: 'sun',
  'gas-table': 'gas',
};
export const providesOf = (item: Item): Provides | undefined => PROVIDES[item.name];

const ALL: readonly Provides[] = ['spectra', 'sun', 'gas'];

/** The sets that would be fetched for `kinds`: missing, fetchable, and what they are for. */
export const wanted = (items: readonly Item[], kinds: readonly Provides[] = ALL) =>
  items.filter((i) => {
    const kind = providesOf(i);
    return i.needed && kind !== undefined && kinds.includes(kind);
  });

/** What is still to download for them, bytes. */
export const remaining = (items: readonly Item[]) =>
  items.reduce((sum, i) => sum + Math.max(0, (i.bytes ?? 0) - i.present_bytes), 0);

export const total = (items: readonly Item[]) => items.reduce((sum, i) => sum + (i.bytes ?? 0), 0);

export const megabytes = (bytes: number) => {
  const mb = bytes / 1e6;
  return `${mb < 9.95 ? mb.toFixed(1) : Math.round(mb)} MB`;
};

export const present = (item: Item) =>
  item.state === 'installed' || item.state === 'included' || item.state === 'elsewhere';

/** One plain sentence for a set that could not be fetched. */
export function sentence(detail: string): string {
  if (/disk is full|MB free/.test(detail)) return 'The disk is full.';
  if (/cut off/.test(detail)) return 'The download broke off.';
  if (/cannot reach|did not answer|no secure connection/.test(detail))
    return 'The site could not be reached.';
  if (/answered with error|web page|address|redirect|sent|status/.test(detail))
    return 'The site did not send the data.';
  return 'The download did not work.';
}

export const dataQuery = {
  queryKey: ['data'],
  meta: POLL,
  queryFn: () => unwrap(api.GET('/api/v1/data')),
  // While something is being fetched the bar moves by the second.
  refetchInterval: (query: { state: { data?: Listing } }) =>
    query.state.data?.job ? 1_000 : false,
};
