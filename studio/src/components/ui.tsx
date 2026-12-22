import { useEffect, useId, useRef, type ReactNode } from 'react';

import { ApiFailure, Unreachable } from '../api/client';
import { href, navigate } from '../lib/router';

export function Link(props: {
  to: string;
  children: ReactNode;
  className?: string;
  current?: boolean;
  title?: string;
  /** The name read aloud, when what is shown does not say it. */
  label?: string;
  /** The one to open first, marked for the style sheet. */
  newest?: boolean;
  /** Looks like the design system's button of this kind (inside `.ui`). */
  button?: 'main' | 'plain';
}) {
  return (
    <a
      data-kind={props.button}
      href={props.to}
      className={props.className}
      title={props.title}
      aria-label={props.label}
      data-newest={props.newest || undefined}
      aria-current={props.current ? 'page' : undefined}
      onClick={(event) => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0) return;
        event.preventDefault();
        navigate(props.to);
      }}
    >
      {props.children}
    </a>
  );
}

/** A modal dialog on the native element: focus is trapped and Escape closes it. */
export function Dialog(props: {
  title: string;
  onClose: () => void;
  children: ReactNode;
  wide?: boolean;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const id = useId();
  useEffect(() => {
    const dialog = ref.current;
    const opener = document.activeElement as HTMLElement | null;
    dialog?.showModal();
    // showModal picks the close button; the field or safe choice marked here is what is meant.
    dialog?.querySelector<HTMLElement>('[data-autofocus]')?.focus();
    return () => {
      dialog?.close();
      opener?.focus?.();
    };
  }, []);
  return (
    <dialog
      ref={ref}
      className={props.wide ? 'dialog wide' : 'dialog'}
      aria-labelledby={id}
      onCancel={(event) => {
        event.preventDefault();
        props.onClose();
      }}
    >
      <header>
        <h2 id={id}>{props.title}</h2>
        <button type="button" className="ghost" onClick={props.onClose} aria-label="Close">
          ✕
        </button>
      </header>
      {props.children}
    </dialog>
  );
}

export function describe(error: unknown): string {
  if (error instanceof ApiFailure || error instanceof Unreachable) return error.message;
  return error instanceof Error ? error.message : String(error);
}

export function Failure(props: { error: unknown; retry?: () => void; title?: string }) {
  const info = props.error instanceof ApiFailure ? props.error.info : undefined;
  return (
    <div className="notice error" role="alert">
      {props.title && <strong>{props.title}</strong>}
      <p>{describe(props.error)}</p>
      {info && info.field_errors.length > 0 && (
        <ul>
          {info.field_errors.map((f) => (
            <li key={f.path + f.message}>
              <code>{f.path}</code> {f.message}
            </li>
          ))}
        </ul>
      )}
      {props.retry && (
        <button type="button" onClick={props.retry}>
          Try again
        </button>
      )}
    </div>
  );
}

export function Loading({ what }: { what: string }) {
  return (
    <p className="loading" role="status">
      <span className="spinner" aria-hidden="true" /> Loading {what}…
    </p>
  );
}

export function Empty(props: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <h2>{props.title}</h2>
      {props.children}
    </div>
  );
}

export function when(utc: string): string {
  const date = new Date(utc);
  const seconds = (Date.now() - date.getTime()) / 1000;
  if (seconds < 60) return 'just now';
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  if (seconds < 86_400) return `${Math.floor(seconds / 3600)} h ago`;
  return date.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
}

export const projectHref = (slug: string, ...rest: string[]) => href('p', slug, ...rest);
