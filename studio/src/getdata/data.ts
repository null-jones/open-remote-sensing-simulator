/** The data ORSS uses, as the Studio sees it: what each set is for, sizes and failures. */
import { api, unwrap, type Schema } from '../api/client';
import { POLL } from '../lib/poll';

export type Item = Schema<'DataItem'>;
export type Listing = Schema<'DataListing'>;
/** What a simulation gets from a set; a set that only goes into building another has none. */
export type Provides = NonNullable<Item['provides']>;
/** Why a set of a `data.fetch` result failed. */
export type Reason =
  'unreachable' | 'interrupted' | 'disk_full' | 'wrong_content' | 'cancelled' | 'busy' | 'other';

const ALL: readonly Provides[] = ['spectra', 'sun', 'gas'];

/** The sets that would be fetched for `kinds`: missing, fetchable, and what they are for. */
export const wanted = (items: readonly Item[], kinds: readonly Provides[] = ALL) =>
  items.filter((i) => i.needed && !!i.provides && kinds.includes(i.provides));

const WORDS: Record<Provides, string> = { spectra: 'spectra', sun: 'sun', gas: 'gas table' };

/** What a button that fetches `chosen` is called. "Data" is all that is missing, so that two
 * buttons of one name always fetch the same; a part of it is named. Empty for a set that
 * nothing needs, whose button stands beside its title. */
export function nameOf(items: readonly Item[], chosen: readonly Item[], models: boolean) {
  const all = wanted(items);
  const names = chosen.map((i) => i.name);
  const parts = chosen.filter((i) => i.needed);
  const data =
    parts.length > 0 && all.every((i) => names.includes(i.name))
      ? 'data'
      : ALL.filter((kind) => parts.some((i) => i.provides === kind))
          .map((kind) => WORDS[kind])
          .join(', ');
  const parted = [...data.split(', '), models ? 'models' : ''].filter(Boolean);
  const last = parted.pop() ?? '';
  return parted.length > 0 ? `${parted.join(', ')} and ${last}` : last;
}

/** What is still to download for them, bytes. */
export const remaining = (items: readonly Item[]) =>
  items.reduce((sum, i) => sum + Math.max(0, (i.bytes ?? 0) - i.present_bytes), 0);

export const total = (items: readonly Item[]) => items.reduce((sum, i) => sum + (i.bytes ?? 0), 0);

export const megabytes = (bytes: number) => {
  const mb = bytes / 1e6;
  if (bytes > 0 && mb < 0.05) return '< 0.1 MB';
  return `${mb < 9.95 ? mb.toFixed(1) : Math.round(mb)} MB`;
};

/** A set's title as a line of its own starts: the catalogue writes some in lower case. */
export const titleOf = (item: Item) => item.title.charAt(0).toUpperCase() + item.title.slice(1);

export const present = (item: Item) =>
  item.state === 'installed' || item.state === 'included' || item.state === 'elsewhere';

/** One plain sentence for why a set could not be fetched. */
const SENTENCES: Record<Reason, string> = {
  unreachable: 'The site could not be reached.',
  interrupted: 'The download broke off.',
  disk_full: 'The disk is full.',
  wrong_content: 'The site did not send the right data.',
  cancelled: 'The download was stopped.',
  busy: 'Another download is running.',
  other: 'The download did not work.',
};
export const sentence = (reason: Reason | null | undefined) => SENTENCES[reason ?? 'other'];

export const dataQuery = {
  queryKey: ['data'],
  meta: POLL,
  queryFn: () => unwrap(api.GET('/api/v1/data')),
  // While something is being fetched the bar moves by the second.
  refetchInterval: (query: { state: { data?: Listing } }) =>
    query.state.data?.job ? 1_000 : false,
};
