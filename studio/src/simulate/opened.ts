/** Which finished pictures a person has opened on Look, kept in this browser. */
const KEPT = 50;
const key = (slug: string) => `orss.opened.${slug}`;

function read(slug: string): string[] {
  try {
    const found: unknown = JSON.parse(localStorage.getItem(key(slug)) ?? '[]');
    return Array.isArray(found) ? found.filter((id): id is string => typeof id === 'string') : [];
  } catch {
    return [];
  }
}

export const wasOpened = (slug: string, productId: string) => read(slug).includes(productId);

export function markOpened(slug: string, productId: string) {
  const rest = read(slug).filter((id) => id !== productId);
  try {
    localStorage.setItem(key(slug), JSON.stringify([...rest, productId].slice(-KEPT)));
  } catch {
    // Storage is full or off: the only loss is which button stands out.
  }
}
