import { useEffect, useId, useRef, type ReactNode } from 'react';

import { IconButton } from './Button';
import { CloseIcon } from './icons';

/** A question that must be answered before going on; mounted while it is open. The native element
 * keeps the focus inside and closes on Escape; the focus returns to where it was. */
export function Dialog(props: {
  title: string;
  onClose: () => void;
  children?: ReactNode;
  /** Buttons, the safe one first; mark what should have the focus with `data-autofocus`. */
  actions?: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const id = useId();
  useEffect(() => {
    const dialog = ref.current;
    const opener = document.activeElement as HTMLElement | null;
    dialog?.showModal();
    dialog?.querySelector<HTMLElement>('[data-autofocus]')?.focus();
    return () => {
      dialog?.close();
      opener?.focus?.();
    };
  }, []);
  return (
    <dialog
      ref={ref}
      className="ui-dialog"
      aria-labelledby={id}
      onCancel={(event) => {
        event.preventDefault();
        props.onClose();
      }}
    >
      <header>
        <h2 id={id}>{props.title}</h2>
        <IconButton label="Close" icon={<CloseIcon />} onClick={props.onClose} />
      </header>
      {props.children}
      {props.actions && <footer>{props.actions}</footer>}
    </dialog>
  );
}
