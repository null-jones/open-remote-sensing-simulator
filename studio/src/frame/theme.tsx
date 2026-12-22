import { useEffect, useState, useSyncExternalStore } from 'react';

import { IconButton, icons } from '../ui';

type Theme = 'dark' | 'light';
const KEY = 'orss.theme';

const media = () => window.matchMedia('(prefers-color-scheme: light)');
const follow = (listener: () => void) => {
  const query = media();
  query.addEventListener('change', listener);
  return () => query.removeEventListener('change', listener);
};

/** The system's theme until one is chosen here; the choice is kept in this browser. */
export function useTheme() {
  const [chosen, setChosen] = useState<Theme | null>(() => {
    const kept = localStorage.getItem(KEY);
    return kept === 'dark' || kept === 'light' ? kept : null;
  });
  const system = useSyncExternalStore(follow, () => (media().matches ? 'light' : 'dark'));
  const theme: Theme = chosen ?? system;
  useEffect(() => {
    document.documentElement.dataset['theme'] = theme;
  }, [theme]);
  const toggle = () => {
    const next = theme === 'dark' ? 'light' : 'dark';
    localStorage.setItem(KEY, next);
    setChosen(next);
  };
  return [theme, toggle] as const;
}

export function ThemeButton({ theme, onToggle }: { theme: Theme; onToggle: () => void }) {
  return (
    <IconButton
      label={theme === 'dark' ? 'Light theme' : 'Dark theme'}
      icon={<icons.ThemeIcon />}
      onClick={onToggle}
    />
  );
}
