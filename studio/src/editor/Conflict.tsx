import { useState } from 'react';

import type { Schema } from '../api/client';
import { Dialog, when } from '../components/ui';
import { both, merge, resolve, type Choice } from './merge';

/** Someone else saved while this text was being edited: say who, and offer a way through. */
export function Conflict(props: {
  mine: string;
  base: string;
  theirs: string;
  revision: Schema<'RevisionInfo'>;
  onUse: (text: string) => void;
  onClose: () => void;
}) {
  const { revision } = props;
  const hunks = merge(props.mine, props.base, props.theirs);
  const clashes = hunks.filter((h) => h.type === 'clash');
  const [choices, setChoices] = useState<Choice[]>([]);
  const combined = resolve(hunks, choices);
  const decided = clashes.every((_, i) => choices[i]);
  const sides = (h: (typeof clashes)[number]) => {
    const options: { id: Choice; title: string; lines: string[] }[] = [
      { id: 'mine', title: 'Yours', lines: h.mine },
      { id: 'theirs', title: `Theirs (${revision.author})`, lines: h.theirs },
    ];
    const kept = both(h);
    if (kept) options.push({ id: 'both', title: 'Keep both', lines: kept });
    return options;
  };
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
            Choose what to keep:
          </p>
        )}
        {clashes.map((h, i) => (
          <fieldset key={i} className="clash">
            <legend>Place {i + 1}</legend>
            {sides(h).map((side) => (
              <label key={side.id}>
                <input
                  type="radio"
                  name={`clash-${i}`}
                  checked={choices[i] === side.id}
                  onChange={() =>
                    setChoices((c) => {
                      const next = [...c];
                      next[i] = side.id;
                      return next;
                    })
                  }
                />
                <span>{side.title}</span>
                <pre>{side.lines.join('\n') || '(removed)'}</pre>
              </label>
            ))}
          </fieldset>
        ))}
        <h3>Result of combining</h3>
        {decided ? (
          <pre className="preview" tabIndex={0} aria-label="Result of combining">
            {combined}
          </pre>
        ) : (
          <p className="muted">Choose each place above to see the result.</p>
        )}
      </div>
      <footer>
        <button type="button" onClick={() => props.onUse(props.theirs)}>
          Discard my changes
        </button>
        <button type="button" onClick={() => props.onUse(props.mine)}>
          Keep my version
        </button>
        <span className="spacer" />
        <button
          type="button"
          className="primary"
          disabled={!decided}
          onClick={() => props.onUse(combined)}
        >
          Combine both
        </button>
      </footer>
    </Dialog>
  );
}
