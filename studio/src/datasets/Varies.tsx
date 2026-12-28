/** What differs from image to image: a row each, which opens to the two ends of its range. */
import { useEffect, useRef, useState } from 'react';

import { useLatest } from '../lib/latest';
import { icons, Info, Segmented, Slider } from '../ui';
import { said, scaleOf, unitOf, type Control, type Value } from './format';

const SETTLE_MS = 400;

/** The value while it is being dragged: written once it has stood still, and on leaving. */
function useDraft(
  value: Value,
  commit: (value: Value) => void,
  hold: (work: Promise<boolean>) => void,
) {
  const sent = useRef<() => void>(undefined);
  const [draft, setDraft] = useState<Value>();
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const latest = useLatest({ draft, commit });
  const send = useRef(() => {
    clearTimeout(timer.current);
    const { draft, commit } = latest.current;
    if (draft !== undefined) commit(draft);
    latest.current.draft = undefined;
    sent.current?.();
    sent.current = undefined;
    setDraft(undefined);
  });
  useEffect(() => () => send.current(), []);
  const set = (next: Value) => {
    setDraft(next);
    latest.current.draft = next;
    if (!sent.current) hold(new Promise((done) => (sent.current = () => done(true))));
    clearTimeout(timer.current);
    timer.current = setTimeout(send.current, SETTLE_MS);
  };
  return [draft ?? value, set] as const;
}

function Row(props: {
  control: Control;
  value: Value;
  disabled: boolean;
  open: boolean;
  onOpen: () => void;
  onChange: (value: Value) => void;
  hold: (work: Promise<boolean>) => void;
}) {
  const { control, open } = props;
  const [value, set] = useDraft(props.value, props.onChange, props.hold);
  const scale = scaleOf(control);
  const slider = (label: string, at: number, change: (v: number) => void) => (
    <Slider
      label={label}
      value={+(at * scale).toFixed(6)}
      min={+(control.min * scale).toFixed(6)}
      max={+(control.max * scale).toFixed(6)}
      step={+(control.step * scale).toFixed(6)}
      unit={unitOf(control)}
      disabled={props.disabled}
      onChange={(v) => change(+(v / scale).toFixed(6))}
    />
  );
  return (
    <li>
      <button type="button" className="datasets-row" aria-expanded={open} onClick={props.onOpen}>
        <b>{control.title}</b>
        {typeof value === 'boolean' ? (
          // a mark, not a word: the page's words are few
          <span>
            <span aria-hidden="true">{value ? '✓' : '–'}</span>
            <span className="ui-sr">{said(control, value)}</span>
          </span>
        ) : (
          <span>{said(control, value)}</span>
        )}
        <icons.DownIcon />
      </button>
      {open && (
        <div className="datasets-range">
          <div className="datasets-about">
            <Info title={control.title}>
              <p>{control.about}</p>
            </Info>
          </div>
          {typeof value === 'boolean' ? (
            <Segmented
              label={control.title}
              value={value ? 'on' : 'off'}
              onChange={(v) => set(v === 'on')}
              options={[
                { value: 'on', label: 'On', disabled: props.disabled },
                { value: 'off', label: 'Off', disabled: props.disabled },
              ]}
            />
          ) : typeof value === 'number' ? (
            slider(control.title, value, set)
          ) : (
            <>
              {slider(`${control.title} from`, value.min, (min) =>
                set({ min, max: Math.max(min, value.max) }),
              )}
              {slider(`${control.title} to`, value.max, (max) =>
                set({ min: Math.min(max, value.min), max }),
              )}
            </>
          )}
        </div>
      )}
    </li>
  );
}

export function Varies(props: {
  controls: readonly Control[];
  values: (control: Control) => Value;
  disabled: boolean;
  onChange: (control: Control, value: Value) => void;
  hold: (work: Promise<boolean>) => void;
}) {
  const [open, setOpen] = useState<string>();
  return (
    <section className="datasets-part" aria-labelledby="datasets-varies">
      <h2 id="datasets-varies">Varies</h2>
      <ul>
        {props.controls.map((control) => (
          <Row
            key={control.id}
            control={control}
            value={props.values(control)}
            disabled={props.disabled}
            open={open === control.id}
            onOpen={() => setOpen(open === control.id ? undefined : control.id)}
            onChange={(value) => props.onChange(control, value)}
            hold={props.hold}
          />
        ))}
      </ul>
    </section>
  );
}
