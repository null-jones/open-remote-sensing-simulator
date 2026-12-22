// An information button: what it holds shows on hover, on focus and on a tap; Escape closes.
// A stand-in until the shared component of studio/src/ui replaces it.
import { useEffect, useId, useRef, useState, type ReactNode } from 'react';

export function About({ label, children }: { label: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  // A click keeps it open when the pointer leaves.
  const [pinned, setPinned] = useState(false);
  const holder = useRef<HTMLSpanElement>(null);
  const id = useId();
  const close = () => {
    setOpen(false);
    setPinned(false);
  };

  useEffect(() => {
    if (!open) return;
    const key = (event: KeyboardEvent) => {
      if (event.key === 'Escape') close();
    };
    const outside = (event: PointerEvent) => {
      if (!holder.current!.contains(event.target as Node)) close();
    };
    document.addEventListener('keydown', key);
    document.addEventListener('pointerdown', outside);
    return () => {
      document.removeEventListener('keydown', key);
      document.removeEventListener('pointerdown', outside);
    };
  }, [open]);

  return (
    <span
      ref={holder}
      className="view3d-about"
      onPointerEnter={(e) => e.pointerType === 'mouse' && setOpen(true)}
      onPointerLeave={(e) => e.pointerType === 'mouse' && !pinned && setOpen(false)}
      onBlur={(e) => !e.currentTarget.contains(e.relatedTarget) && !pinned && setOpen(false)}
    >
      <button
        type="button"
        aria-label={label}
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        // Only the keyboard: a tap or click also focuses, and is handled as a click.
        onFocus={(e) => e.currentTarget.matches(':focus-visible') && setOpen(true)}
        onClick={() => {
          setOpen(!pinned);
          setPinned(!pinned);
        }}
      >
        <span aria-hidden="true">i</span>
      </button>
      {open && (
        <div id={id} role="region" aria-label={label} className="view3d-about-text">
          {children}
        </div>
      )}
    </span>
  );
}
