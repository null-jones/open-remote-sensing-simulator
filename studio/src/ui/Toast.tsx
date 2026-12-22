import { useSyncExternalStore } from 'react';

import { IconButton } from './Button';
import { CloseIcon, StopIcon, TickIcon } from './icons';

export type Toast = { id: number; text: string; bad: boolean };

const STAY_MS = 6_000;

/** Short news about something just done. Good news leaves by itself, unless it is being read; bad
 * news stays until it is closed. */
export function createToasts() {
  let list: readonly Toast[] = [];
  let next = 1;
  let held = false;
  const listeners = new Set<() => void>();
  const timers = new Map<number, ReturnType<typeof setTimeout>>();
  const set = (now: readonly Toast[]) => {
    list = now;
    listeners.forEach((l) => l());
  };
  const close = (id: number) => {
    clearTimeout(timers.get(id));
    timers.delete(id);
    set(list.filter((t) => t.id !== id));
  };
  const start = (toast: Toast) => {
    if (!toast.bad && !held)
      timers.set(
        toast.id,
        setTimeout(() => close(toast.id), STAY_MS),
      );
  };
  return {
    show(text: string, { bad = false } = {}) {
      const toast = { id: next++, text, bad };
      set([...list.filter((t) => t.text !== text), toast].slice(-3));
      start(toast);
      return toast.id;
    },
    close,
    /** While the pointer or the focus is on the toasts, none leaves. */
    hold(on: boolean) {
      held = on;
      timers.forEach((timer) => clearTimeout(timer));
      timers.clear();
      if (!on) list.forEach(start);
    },
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
    get: () => list,
  };
}

export const toasts = createToasts();

/** Put once, near the end of the page. */
export function Toasts({ store = toasts }: { store?: ReturnType<typeof createToasts> }) {
  const list = useSyncExternalStore(store.subscribe, store.get, store.get);
  return (
    <div
      className="ui-toasts"
      role="status"
      onPointerEnter={() => store.hold(true)}
      onPointerLeave={() => store.hold(false)}
      onFocus={() => store.hold(true)}
      onBlur={() => store.hold(false)}
    >
      {list.map((toast) => (
        <div key={toast.id} className="ui-toast" data-bad={toast.bad || undefined}>
          {toast.bad ? <StopIcon /> : <TickIcon />}
          <span>{toast.text}</span>
          <IconButton
            label="Dismiss"
            icon={<CloseIcon />}
            onClick={() => {
              store.close(toast.id);
              store.hold(false); // The button is gone, so no blur or leave will follow.
            }}
          />
        </div>
      ))}
    </div>
  );
}
