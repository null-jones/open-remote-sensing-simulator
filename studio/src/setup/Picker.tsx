/** Every shipped sensor by name, to choose one from: no file to write. */
import { useState, type KeyboardEvent } from 'react';

import type { components } from '../api/schema';
import { Link, projectHref } from '../components/ui';
import { Dialog } from '../ui';
import { sizeText } from './choices';

export type SensorEntry = components['schemas']['SensorEntry'];

const GROUPS = [
  ['drone', 'Drone'],
  ['aircraft', 'Aircraft'],
  ['satellite', 'Satellite'],
] as const;

/** "10 bands · 400–2500 nm · 5.3 m". */
export const sensorLine = (e: SensorEntry) =>
  `${e.bands} ${e.bands === 1 ? 'band' : 'bands'} · ${Math.round(e.first_nm)}–${Math.round(
    e.last_nm,
  )} nm · ${sizeText(e.gsd_m)}`;

/** Those whose name, platform or line holds every word typed. */
export function matching(entries: readonly SensorEntry[], search: string): SensorEntry[] {
  const words = search.toLowerCase().split(/\s+/).filter(Boolean);
  return entries.filter((e) => {
    const text = `${e.name} ${e.id} ${e.platform} ${sensorLine(e)}`.toLowerCase();
    return words.every((w) => text.includes(w));
  });
}

export function Picker(props: {
  slug: string;
  entries: readonly SensorEntry[];
  onPick: (entry: SensorEntry) => void;
  onClose: () => void;
}) {
  const [search, setSearch] = useState('');
  const found = matching(props.entries, search);
  // Up and down move along the rows; Enter in the search takes the first one found.
  const keys = (event: KeyboardEvent<HTMLDivElement>) => {
    const rows = [...event.currentTarget.querySelectorAll<HTMLElement>('input, li > *, p > a')];
    const at = rows.indexOf(document.activeElement as HTMLElement);
    const way = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (way && at >= 0) {
      event.preventDefault();
      rows[(at + way + rows.length) % rows.length]!.focus();
    }
  };
  return (
    <Dialog title="Sensors" onClose={props.onClose}>
      <div className="setup-picker" onKeyDown={keys}>
        <input
          type="search"
          data-autofocus
          aria-label="Search sensors"
          placeholder="Search"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          onKeyDown={(e) => {
            if (e.key !== 'Enter' || !found[0]) return;
            // Or the key would also press the button the focus returns to, and reopen this.
            e.preventDefault();
            props.onPick(found[0]);
          }}
        />
        {GROUPS.map(([platform, title]) => {
          const here = found.filter((e) => e.platform === platform);
          if (!here.length) return null;
          return (
            <section key={platform} aria-label={title}>
              <h3>{title}</h3>
              <ul>
                {here.map((e) => (
                  <li key={`${e.kind}:${e.id}`}>
                    <button type="button" onClick={() => props.onPick(e)}>
                      <span>{e.name}</span>
                      <small>{sensorLine(e)}</small>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          );
        })}
        {!found.length && <p role="status">None found</p>}
        <p>
          <Link to={projectHref(props.slug, 'documents')}>Write your own</Link>
        </p>
      </div>
    </Dialog>
  );
}
