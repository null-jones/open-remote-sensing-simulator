import { useId, type ReactNode } from 'react';

import { TickIcon } from './icons';

type Base<T extends string> = {
  /** What is chosen here; read aloud, not shown. */
  label: string;
  value: T;
  onChange: (value: T) => void;
};

/** Two to five short choices, all in sight. Radio buttons underneath: one tab stop, arrow keys. */
export function Segmented<T extends string>({
  label,
  value,
  onChange,
  options,
}: Base<T> & { options: readonly { value: T; label: string; disabled?: boolean }[] }) {
  const name = useId();
  return (
    <fieldset className="ui-segmented">
      <legend className="ui-sr">{label}</legend>
      {options.map((o) => (
        <label key={o.value}>
          <input
            type="radio"
            name={name}
            value={o.value}
            checked={o.value === value}
            disabled={o.disabled}
            onChange={() => onChange(o.value)}
          />
          <span>{o.label}</span>
        </label>
      ))}
    </fieldset>
  );
}

export type Card<T extends string> = {
  value: T;
  name: string;
  /** The one figure that tells the cards apart, such as the pixel size. */
  figure?: ReactNode;
  picture: ReactNode;
  disabled?: boolean;
};

/** A choice made by looking: a picture, a name and one figure. Anything more goes in a note. */
export function Cards<T extends string>({
  label,
  value,
  onChange,
  cards,
}: Base<T> & { cards: readonly Card<T>[] }) {
  const name = useId();
  return (
    <fieldset className="ui-cards">
      <legend className="ui-sr">{label}</legend>
      {cards.map((c) => (
        <label key={c.value}>
          <input
            type="radio"
            name={name}
            value={c.value}
            checked={c.value === value}
            disabled={c.disabled}
            onChange={() => onChange(c.value)}
          />
          <span className="ui-card">
            <span className="ui-card-picture">{c.picture}</span>
            <span className="ui-card-text">
              <b>{c.name}</b>
              {c.figure != null && <span>{c.figure}</span>}
            </span>
            <span className="ui-card-tick">
              <TickIcon />
            </span>
          </span>
        </label>
      ))}
    </fieldset>
  );
}

/** For more than five choices, or long names. The browser's own list, so it works everywhere. */
export function Select<T extends string>({
  label,
  value,
  onChange,
  options,
  hideLabel = false,
  disabled,
}: Base<T> & {
  options: readonly { value: T; label: string; disabled?: boolean }[];
  hideLabel?: boolean;
  disabled?: boolean;
}) {
  const id = useId();
  return (
    <span className="ui-row">
      <label htmlFor={id} className={hideLabel ? 'ui-sr' : 'ui-label'}>
        {label}
      </label>
      <select
        id={id}
        className="ui-select"
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value as T)}
      >
        {options.map((o) => (
          <option key={o.value} value={o.value} disabled={o.disabled}>
            {o.label}
          </option>
        ))}
      </select>
    </span>
  );
}
