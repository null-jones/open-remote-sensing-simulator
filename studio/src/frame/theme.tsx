import { useEffect, useState, useSyncExternalStore } from 'react';

import { IconButton, icons } from '../ui';

type Theme = 'dark' | 'light';
export type ThemeChoice = Theme | 'system';
const KEY = 'orss.theme';

const media = () => window.matchMedia('(prefers-color-scheme: light)');
const follow = (listener: () => void) => {
  const query = media();
  query.addEventListener('change', listener);
  return () => query.removeEventListener('change', listener);
};

/** What the browser kept; anything else, or a browser that keeps nothing, follows the system. */
export function keptTheme(read: () => string | null): ThemeChoice {
  try {
    const kept = read();
    return kept === 'dark' || kept === 'light' ? kept : 'system';
  } catch {
    return 'system';
  }
}

/** From the system's theme to the opposite of what it shows, so that the press is seen; then
 * the other theme, then the system's again. */
export function nextTheme(choice: ThemeChoice, system: Theme): ThemeChoice {
  const opposite: Theme = system === 'dark' ? 'light' : 'dark';
  return choice === 'system' ? opposite : choice === opposite ? system : 'system';
}

/** The system's theme until one is chosen here; the choice is kept in this browser. */
export function useTheme() {
  const [choice, setChoice] = useState(() => keptTheme(() => localStorage.getItem(KEY)));
  const system = useSyncExternalStore<Theme>(follow, () => (media().matches ? 'light' : 'dark'));
  const theme: Theme = choice === 'system' ? system : choice;
  useEffect(() => {
    document.documentElement.dataset['theme'] = theme;
  }, [theme]);
  const onToggle = () => {
    const next = nextTheme(choice, system);
    setChoice(next);
    try {
      if (next === 'system') localStorage.removeItem(KEY);
      else localStorage.setItem(KEY, next);
    } catch {
      // A full or blocked storage keeps nothing: the choice holds until the page is left.
    }
  };
  return { choice, onToggle };
}

export function ThemeButton({ choice, onToggle }: { choice: ThemeChoice; onToggle: () => void }) {
  return <IconButton label={`Theme: ${choice}`} icon={<icons.ThemeIcon />} onClick={onToggle} />;
}
