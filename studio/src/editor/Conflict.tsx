import { useState } from 'react';

import type { Schema } from '../api/client';
import { Dialog, when } from '../components/ui';
import { merge, resolve } from './merge';

/** Someone else saved while this text was being edited: say who, and offer a way through. */
export function Conflict(props: {
  mine: string;
  base: string;
  theirs: string;
  revision: Schema<'RevisionInfo'>;
  onUse: (text: string, saveNow: boolean) => void;
  onClose: () => void;
}) {
  const { revision } = props;
  const hunks = merge(props.mine, props.base, props.theirs);
  const clashes = hunks.filter((h) => h.type === 'clash');
  const [choices, setChoices] = useState<('mine' | 'theirs')[]>([]);
  const combined = resolve(hunks, choices);
  const decided = clashes.every((_, i) => choices[i]);
  return (
    <Dialog title="This document changed while you were editing" onClose={props.onClose} wide>
      <div className="dialog-body">
        <p>
          <strong>{revision.author}</strong> saved revision {revision.number}{' '}
          {when(revision.timestamp_utc)}
          {revision.message && <> — “{revision.message}”</>}. Nothing of yours is lost, and every
          saved revision stays in the history.
        </p>
        {clashes.length === 0 ? (
          <p>Your changes and theirs are in different places, so they can be combined.</p>
        ) : (
          <p>
            You both changed {clashes.length === 1 ? 'one place' : `${clashes.length} places`}.
            Choose which to keep:
          </p>
        )}
        {clashes.map((h, i) => (
          <fieldset key={i} className="clash">
            <legend>Place {i + 1}</legend>
            {(['mine', 'theirs'] as const).map((side) => (
              <label key={side}>
                <input
                  type="radio"
                  name={`clash-${i}`}
                  checked={choices[i] === side}
                  onChange={() =>
                    setChoices((c) => {
                      const next = [...c];
                      next[i] = side;
                      return next;
                    })
                  }
                />
                <span>{side === 'mine' ? 'Yours' : `Theirs (${revision.author})`}</span>
                <pre>{(h.type === 'clash' ? h[side] : []).join('\n') || '(removed)'}</pre>
              </label>
            ))}
          </fieldset>
        ))}
      </div>
      <footer>
        <button type="button" onClick={() => props.onUse(props.theirs, false)}>
          Discard my changes
        </button>
        <button type="button" onClick={() => props.onUse(props.mine, false)}>
          Keep my version
        </button>
        <span className="spacer" />
        <button
          type="button"
          className="primary"
          disabled={!decided}
          onClick={() => props.onUse(combined, false)}
        >
          Combine both
        </button>
      </footer>
    </Dialog>
  );
}
