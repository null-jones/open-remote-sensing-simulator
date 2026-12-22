import { useId, type ReactNode } from 'react';

import { opensElsewhere } from './click';

export type Stage<T extends string> = {
  id: T;
  label: string;
  icon: ReactNode;
  /** How far the way to this stage is done, 0 to 1. */
  reached?: number;
  /** A word under the name, such as "changed". */
  mark?: string;
  /** The mark is news, not something to look at again. */
  calm?: boolean;
  /** Read aloud with the name: what the line and the mark show. */
  says?: string;
  /** Where the stage is. With one, it is a link: it opens in a new tab and can be bookmarked. */
  href?: string;
  /** Not offered on a phone. */
  wideOnly?: boolean;
};

/** The stages of the work, in order. A bar at the bottom on a phone. */
export function StageRail<T extends string>(props: {
  stages: readonly Stage<T>[];
  /** None while it is not yet known which stage is shown. */
  current?: T;
  onGo: (id: T) => void;
  top?: ReactNode;
  children?: ReactNode;
}) {
  const id = useId();
  return (
    <nav className="ui-rail" aria-label="Stages">
      {props.top && <div className="ui-rail-top">{props.top}</div>}
      <ol>
        {props.stages.map((stage) => (
          <li
            key={stage.id}
            data-wide-only={stage.wideOnly || undefined}
            style={{ '--reached': stage.reached ?? 0 } as React.CSSProperties}
          >
            <StageItem
              stage={stage}
              current={stage.id === props.current}
              onGo={() => props.onGo(stage.id)}
              saysId={stage.says ? `${id}-${stage.id}` : undefined}
            />
            {stage.says && (
              <span className="ui-sr" id={`${id}-${stage.id}`}>
                {stage.says}
              </span>
            )}
          </li>
        ))}
      </ol>
      {props.children && <div className="ui-rail-end">{props.children}</div>}
    </nav>
  );
}

function StageItem<T extends string>(props: {
  stage: Stage<T>;
  current: boolean;
  onGo: () => void;
  saysId?: string;
}) {
  const { stage } = props;
  const inside = (
    <>
      {stage.icon}
      {stage.label}
      {stage.mark && (
        <span className="ui-rail-mark" data-calm={stage.calm || undefined} aria-hidden="true">
          {stage.mark}
        </span>
      )}
    </>
  );
  if (stage.href === undefined)
    return (
      <button
        type="button"
        aria-current={props.current ? 'step' : undefined}
        aria-describedby={props.saysId}
        onClick={props.onGo}
      >
        {inside}
      </button>
    );
  return (
    <a
      href={stage.href}
      aria-current={props.current ? 'page' : undefined}
      aria-describedby={props.saysId}
      onClick={(event) => {
        if (opensElsewhere(event)) return;
        event.preventDefault();
        props.onGo();
      }}
    >
      {inside}
    </a>
  );
}
