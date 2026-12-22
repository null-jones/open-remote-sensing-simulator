/** Work in named stages, each filling in turn. The stage's name is shown; the bar has no text. */
export function Progress(props: {
  label: string;
  stages: readonly string[];
  /** The stage being done, counted from 0; `stages.length` when all are finished. */
  stage: number;
  /** How much of that stage is done, 0 to 1; left out while it cannot be told. */
  done?: number;
}) {
  const { stages, stage, done } = props;
  const finished = stage >= stages.length;
  const part = Math.min(1, Math.max(0, done ?? 0));
  const percent = Math.floor(((finished ? stages.length : stage + part) / stages.length) * 100);
  const name = finished ? 'Finished' : (stages[stage] ?? '');
  return (
    <div className="ui-progress">
      <div
        role="progressbar"
        aria-label={props.label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        aria-valuetext={finished ? name : `${name}, ${percent} %`}
        className="ui-progress-bar"
      >
        {stages.map((s, i) => (
          <i
            key={s}
            title={s}
            data-unknown={(i === stage && done === undefined) || undefined}
            style={
              {
                '--done': finished || i < stage ? 1 : i === stage ? part : 0,
              } as React.CSSProperties
            }
          />
        ))}
      </div>
      <span>{name}</span>
    </div>
  );
}
