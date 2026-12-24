import { useEffect, useId, useState, type KeyboardEvent, type ReactNode } from 'react';

import { useLatest } from '../lib/latest';
import { decimals, formatNumber, readNumber, snap, unitText, type Limits } from './numbers';

type NumberProps = Limits & {
  label: string;
  value: number;
  onChange: (value: number) => void;
  unit?: string;
  /** Digits shown; as many as the step has if left out. A typed value keeps all of its own. */
  digits?: number;
  disabled?: boolean;
};

const show = (value: number, digits: number) =>
  formatNumber(value, Math.max(digits, Math.min(6, decimals(value))));

/** A number typed exactly. Enter or leaving the field applies it, Escape takes it back, the up and
 * down keys move by a step (ten with Shift). A value outside the limits is refused and says so. */
export function NumberField(
  props: NumberProps & {
    hideLabel?: boolean;
    /** A refusal that came from elsewhere, said at the field. */
    problem?: string;
    /** A typed value outside min and max is passed on, for somebody else to refuse; the arrow
     * keys still stop there. */
    passOutside?: boolean;
  },
) {
  const { label, value, onChange, unit = '', min, max, step, disabled, hideLabel } = props;
  const id = useId();
  const [draft, setDraft] = useState<string>();
  const limits = props.passOutside ? { min: -Infinity, max: Infinity } : { min, max };
  const read = draft === undefined ? undefined : readNumber(draft, limits);
  const [refused, setRefused] = useState(false);
  const own = refused && read && 'problem' in read ? read.problem : undefined;
  const problem = own ?? (draft === undefined ? props.problem : undefined);
  const digits = props.digits ?? decimals(step);

  const reset = () => {
    setDraft(undefined);
    setRefused(false);
  };
  const apply = () => {
    if (!read) return;
    if ('problem' in read) return setRefused(true);
    reset();
    if (read.value !== value) onChange(read.value);
  };
  // A field that goes (another page, browser back) applies what was typed into it.
  const latest = useLatest(apply);
  useEffect(() => () => latest.current(), [latest]);
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === 'Enter') apply();
    if (event.key === 'Escape' && draft !== undefined) {
      event.preventDefault(); // Takes the text back; does not also close a dialog around it.
      event.stopPropagation();
      reset();
    }
    const way = { ArrowUp: 1, ArrowDown: -1 }[event.key];
    if (way) {
      event.preventDefault();
      reset();
      const from = read && 'value' in read ? read.value : value;
      onChange(snap(from + way * step * (event.shiftKey ? 10 : 1), { min, max, step }));
    }
  };
  return (
    <span className="ui-number">
      <label htmlFor={id} className={hideLabel ? 'ui-sr' : 'ui-label'}>
        {label}
      </label>
      <span className="ui-field" data-bad={problem ? true : undefined}>
        <input
          id={id}
          inputMode="decimal"
          autoComplete="off"
          size={Math.max(show(value, digits).length, 3)}
          value={draft ?? show(value, digits)}
          disabled={disabled}
          aria-invalid={problem ? true : undefined}
          aria-describedby={problem ? `${id}-problem` : unit ? `${id}-unit` : undefined}
          onChange={(e) => {
            setDraft(e.target.value);
            setRefused(false);
          }}
          onBlur={apply}
          onKeyDown={onKeyDown}
        />
        {unit && (
          <span id={`${id}-unit`} className="ui-unit">
            {unitText(unit)}
          </span>
        )}
      </span>
      <span role="alert" id={`${id}-problem`} className="ui-problem">
        {problem}
      </span>
    </span>
  );
}

/** A value found by feel or typed exactly: the slider moves in steps, the field takes any value. */
export function Slider(props: NumberProps & { note?: ReactNode }) {
  const { label, value, onChange, min, max, step, unit = '', disabled, note } = props;
  const digits = props.digits ?? decimals(step);
  const filled = max > min ? ((value - min) / (max - min)) * 100 : 0;
  return (
    <div className="ui-slider">
      <span className="ui-slider-head">
        <span className="ui-label" aria-hidden="true">
          {label}
        </span>
        {note}
      </span>
      <input
        type="range"
        aria-label={label}
        aria-valuetext={show(value, digits) + unitText(unit)}
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        style={{ '--filled': `${filled}%` } as React.CSSProperties}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <NumberField {...props} label={`${label}, exact`} hideLabel />
    </div>
  );
}
