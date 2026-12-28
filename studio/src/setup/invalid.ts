import { useEffect, useState } from 'react';

/** What a field is called, for a person: "Time (UTC)" is "time". */
const nameOf = (field: HTMLInputElement) =>
  (field.getAttribute('aria-label') ?? field.labels?.[0]?.textContent ?? 'field')
    .replace(/\s*\(.*\)$/, '')
    .toLowerCase();

/** The first field of Set up that holds something it cannot use: nothing is simulated while
 * there is one. */
export function useInvalidField(): string | undefined {
  const [found, setFound] = useState<string>();
  useEffect(() => {
    const look = () => {
      const bad = document.querySelector<HTMLInputElement>('.setup [aria-invalid="true"]');
      setFound(bad ? nameOf(bad) : undefined);
    };
    const observer = new MutationObserver(look);
    observer.observe(document.body, {
      subtree: true,
      childList: true,
      attributes: true,
      attributeFilter: ['aria-invalid'],
    });
    look();
    return () => observer.disconnect();
  }, []);
  return found;
}
