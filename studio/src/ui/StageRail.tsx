import type { ReactNode } from 'react';

export type Stage<T extends string> = {
  id: T;
  label: string;
  icon: ReactNode;
  /** How far the way to this stage is done, 0 to 1. */
  reached?: number;
  /** A word under the name, such as "changed". */
  mark?: string;
  /** Not offered on a phone. */
  wideOnly?: boolean;
};

/** The stages of the work, in order. A bar at the bottom on a phone. */
export function StageRail<T extends string>(props: {
  stages: readonly Stage<T>[];
  current: T;
  onGo: (id: T) => void;
  top?: ReactNode;
  children?: ReactNode;
}) {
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
            <button
              type="button"
              aria-current={stage.id === props.current ? 'step' : undefined}
              onClick={() => props.onGo(stage.id)}
            >
              {stage.icon}
              {stage.label}
              {stage.mark && <span className="ui-rail-mark">{stage.mark}</span>}
            </button>
          </li>
        ))}
      </ol>
      {props.children && <div className="ui-rail-end">{props.children}</div>}
    </nav>
  );
}
