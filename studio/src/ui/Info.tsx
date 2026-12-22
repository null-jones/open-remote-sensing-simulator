import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react';

import { CautionIcon, DownIcon, InfoIcon, StopIcon } from './icons';
import { place } from './place';

export type Severity = 'note' | 'caution' | 'bad';

const ICONS = { note: InfoIcon, caution: CautionIcon, bad: StopIcon };
const WORDS = { note: 'Note', caution: 'Caution', bad: 'Problem' };
const PHONE = '(max-width: 599px)';

/** Only one note is open at a time. */
let closeOther: (() => void) | undefined;

function Popup({
  mark,
  id,
  title,
  children,
}: {
  mark: React.RefObject<HTMLButtonElement | null>;
  id: string;
  title?: string;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const popup = ref.current!;
    const button = mark.current!;
    popup.showPopover();
    const put = () => {
      const at = button.getBoundingClientRect();
      if (window.matchMedia(PHONE).matches) {
        // A sheet at the bottom (ui.css). Bring the mark, and what is above it, over the sheet.
        popup.removeAttribute('style');
        const hidden = at.bottom + 8 - popup.getBoundingClientRect().top;
        const scroller = scrollerOf(button);
        if (hidden > 0) scroller.scrollBy({ top: hidden });
        return;
      }
      const spot = place({
        mark: at,
        about: (button.closest('[data-ui-about]') ?? button).getBoundingClientRect(),
        pictures: [...document.querySelectorAll('[data-ui-picture]')].map((p) =>
          p.getBoundingClientRect(),
        ),
        window: { width: window.innerWidth, height: window.innerHeight },
        heightAt: (width) => {
          popup.style.width = `${width}px`;
          return popup.offsetHeight;
        },
      });
      popup.style.width = `${spot.width}px`;
      popup.style.left = `${spot.left}px`;
      popup.style.top = `${spot.top}px`;
    };
    put();
    const observer = new ResizeObserver(put); // An item inside can open and grow.
    observer.observe(popup);
    window.addEventListener('resize', put);
    window.addEventListener('scroll', put, true);
    return () => {
      observer.disconnect();
      window.removeEventListener('resize', put);
      window.removeEventListener('scroll', put, true);
    };
  }, [mark]);
  return (
    <div ref={ref} id={id} className="ui-popup" popover="manual" role="group" aria-label={title}>
      {children}
    </div>
  );
}

function scrollerOf(element: Element): Element {
  for (let e = element.parentElement; e; e = e.parentElement)
    if (e.scrollHeight > e.clientHeight && /auto|scroll/.test(getComputedStyle(e).overflowY))
      return e;
  return document.scrollingElement ?? document.documentElement;
}

function Marked(props: {
  label: string;
  title?: string;
  severity: Severity;
  count?: number;
  children: ReactNode;
}) {
  const [state, setState] = useState<'shut' | 'open' | 'kept'>('shut');
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const quiet = useRef(false); // Focus that comes back after Escape must not open it again.
  const id = useId();
  const open = state !== 'shut';
  const Icon = ICONS[props.severity];

  const shut = useCallback(() => setState('shut'), []);
  const after = (ms: number, run: () => void) => {
    clearTimeout(timer.current);
    timer.current = setTimeout(run, ms);
  };
  useEffect(() => () => clearTimeout(timer.current), []);
  useEffect(() => {
    if (!open) return;
    closeOther?.();
    closeOther = shut;
    const outside = (event: PointerEvent) => {
      if (!root.current?.contains(event.target as Node)) shut();
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      event.preventDefault(); // Closes the note, not the dialog it may stand in.
      event.stopPropagation();
      if (root.current?.contains(document.activeElement)) {
        quiet.current = true;
        button.current?.focus();
        quiet.current = false;
      }
      shut();
    };
    document.addEventListener('pointerdown', outside);
    document.addEventListener('keydown', escape, true);
    return () => {
      if (closeOther === shut) closeOther = undefined;
      document.removeEventListener('pointerdown', outside);
      document.removeEventListener('keydown', escape, true);
    };
  }, [open, shut]);

  return (
    <div
      ref={root}
      className="ui-info"
      onPointerEnter={(e) => {
        if (e.pointerType === 'mouse')
          after(140, () => setState((s) => (s === 'shut' ? 'open' : s)));
      }}
      onPointerLeave={(e) => {
        if (e.pointerType === 'mouse')
          after(180, () => setState((s) => (s === 'open' ? 'shut' : s)));
      }}
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget) && e.relatedTarget) shut();
      }}
    >
      <button
        ref={button}
        type="button"
        className="ui-info-mark"
        data-severity={props.severity}
        data-count={props.count === undefined ? undefined : true}
        aria-label={props.label}
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        aria-describedby={open ? id : undefined}
        onFocus={(e) => {
          if (!quiet.current && e.currentTarget.matches(':focus-visible'))
            setState((s) => (s === 'shut' ? 'open' : s));
        }}
        onClick={() => {
          clearTimeout(timer.current);
          setState((s) => (s === 'kept' ? 'shut' : 'kept'));
        }}
      >
        <Icon />
        {props.count}
      </button>
      {open && (
        <Popup mark={button} id={id} title={props.title}>
          {props.children}
        </Popup>
      )}
    </div>
  );
}

/**
 * The one way to say more: why, how it was worked out, what it leaves out. Opens on hover, on
 * keyboard focus and on click or tap; a click keeps it open; Escape closes it. It never covers a
 * picture (`data-ui-picture`) or what it is about (the nearest `data-ui-about`, such as a Panel).
 */
export function Info(props: { title: string; severity?: Severity; children: ReactNode }) {
  return (
    <Marked label={`About ${props.title}`} title={props.title} severity={props.severity ?? 'note'}>
      <h3>{props.title}</h3>
      {props.children}
    </Marked>
  );
}

export type Caveat = { title: string; severity: Severity; detail: ReactNode };

const RANK: Record<Severity, number> = { bad: 0, caution: 1, note: 2 };
export const worst = (items: readonly Pick<Caveat, 'severity'>[]): Severity =>
  items.reduce<Severity>((w, i) => (RANK[i.severity] < RANK[w] ? i.severity : w), 'note');

/** What limits a result: the worst severity and a count; inside, short titles that open. */
export function Caveats({ items }: { items: readonly Caveat[] }) {
  const name = useId();
  if (items.length === 0) return null;
  const severity = worst(items);
  const sorted = [...items].sort((a, b) => RANK[a.severity] - RANK[b.severity]);
  const n = `${items.length} ${items.length === 1 ? 'caveat' : 'caveats'}`;
  return (
    <Marked
      label={`${n}, worst: ${WORDS[severity].toLowerCase()}`}
      title="Caveats"
      severity={severity}
      count={items.length}
    >
      {sorted.map((item) => {
        const Icon = ICONS[item.severity];
        return (
          <details key={item.title} name={name}>
            <summary>
              <span data-severity={item.severity}>
                <Icon />
                <span className="ui-sr">{WORDS[item.severity]}: </span>
              </span>
              {item.title}
              <DownIcon />
            </summary>
            <div>{item.detail}</div>
          </details>
        );
      })}
    </Marked>
  );
}
