import type { ReactNode } from 'react';

/** Codes, paths and logs: there for whoever wants them, and closed until asked. */
export function Technical({ children }: { children: ReactNode }) {
  return (
    <details className="technical">
      <summary>Technical details</summary>
      {children}
    </details>
  );
}
