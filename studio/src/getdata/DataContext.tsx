import { createContext, useContext, type ReactNode } from 'react';

import { useFetching, type Fetching } from './fetching';

const Context = createContext<Fetching | undefined>(undefined);

/** One watch of the fetch for the whole page, so that every button and bar agree. */
export function DataProvider({ children }: { children: ReactNode }) {
  return <Context.Provider value={useFetching()}>{children}</Context.Provider>;
}

export function useData(): Fetching {
  const found = useContext(Context);
  if (!found) throw new Error('useData needs a DataProvider');
  return found;
}
