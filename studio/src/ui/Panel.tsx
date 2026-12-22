import { useId, type ReactNode } from 'react';

/** A titled part of the workspace. Its notes open beside it, never on top of it. */
export function Panel(props: {
  title: string;
  /** An `Info` or `Caveats`, next to the title. */
  note?: ReactNode;
  /** At the far end of the title line: a figure or a control. */
  end?: ReactNode;
  children?: ReactNode;
}) {
  const id = useId();
  return (
    <section className="ui-panel" aria-labelledby={id} data-ui-about>
      <div className="ui-panel-head">
        <h2 id={id}>{props.title}</h2>
        {props.note}
        {props.end != null && <span className="ui-panel-end">{props.end}</span>}
      </div>
      {props.children}
    </section>
  );
}
