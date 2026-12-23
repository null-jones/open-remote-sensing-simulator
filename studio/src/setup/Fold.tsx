import { useState, useSyncExternalStore, type ReactNode } from 'react';

import { icons } from '../ui';

const NARROW = '(max-width: 800px)';

function subscribe(listener: () => void) {
  const query = window.matchMedia(NARROW);
  query.addEventListener('change', listener);
  return () => query.removeEventListener('change', listener);
}

/** On a narrow screen one row that says what is chosen and opens in place; else what it holds. */
export function Fold(props: { title: string; summary: ReactNode; children: ReactNode }) {
  const narrow = useSyncExternalStore(subscribe, () => window.matchMedia(NARROW).matches);
  const [open, setOpen] = useState(false);
  if (!narrow) return <>{props.children}</>;
  return (
    <div className="setup-fold">
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}>
        <b>{props.title}</b>
        <span>{props.summary}</span>
        <icons.DownIcon />
      </button>
      {open && props.children}
    </div>
  );
}
