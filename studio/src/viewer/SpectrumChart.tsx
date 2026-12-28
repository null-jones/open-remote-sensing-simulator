import { useEffect, useRef, useState, type KeyboardEvent } from 'react';

import { format, threeDigits, lineRuns, nearestBand, ticks } from './math';
import { shapeOf, type Shape } from './shapes';

export interface Curve {
  id: string;
  name: string;
  color: string;
  /** Curves differ by dash and marker as well as colour. */
  slot: number;
  values: (number | null)[];
  std?: (number | null)[];
  count?: number[];
  /** What the curve is called to a person, where that is not `name`. */
  label?: string;
  /** Its spectrum is partly typed in: the points are hollow and the values marked. */
  approx?: boolean;
  /** Its own band positions, where they are not the chart's. */
  x?: number[];
  /** A line style, where `slot` does not give it: of two pictures compared, which one. */
  dash?: string;
  /** Mark some points even of a long spectrum, so that its shape tells the pixel. */
  marked?: boolean;
}

export const DASHES = ['', '7 3', '2 3', '9 3 2 3', '14 4', '4 2', '1 2', '10 2 3 2 3 2'];

function Point(props: { shape: Shape; x: number; y: number; color: string; hollow?: boolean }) {
  const { shape, x, y } = props;
  const paint = props.hollow
    ? { fill: 'var(--ui-panel)', stroke: props.color, strokeWidth: 1.5, 'data-hollow': true }
    : { fill: props.color };
  if (shape === 'circle') return <circle cx={x} cy={y} r={3} {...paint} />;
  if (shape === 'square') return <rect x={x - 3} y={y - 3} width={6} height={6} {...paint} />;
  return <path d={`M${x} ${y - 4.5}l4.5 4.5l-4.5 4.5l-4.5 -4.5z`} {...paint} />;
}

export function SpectrumChart(props: {
  x: number[];
  xLabel: string;
  /** The unit as it is to be written. */
  unit: string;
  curves: Curve[];
  shown: number[];
  onBand: (band: number) => void;
}) {
  const { x, curves } = props;
  const box = useRef<HTMLDivElement>(null);
  const [{ width, height }, setSize] = useState({ width: 600, height: 240 });
  const [hover, setHover] = useState<number>();

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) =>
      setSize({ width: entry!.contentRect.width, height: entry!.contentRect.height }),
    );
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, []);

  const left = 64;
  const right = 22;
  const top = 8;
  const bottom = 38;
  const all = curves.flatMap((c) =>
    c.values.flatMap((v, i) => {
      if (v === null) return [];
      const s = c.std?.[i] ?? 0;
      return [v - s, v + s];
    }),
  );
  const lo = all.length ? Math.min(0, ...all) : 0;
  let hi = all.length ? Math.max(...all) : 1;
  if (!(hi > lo)) hi = lo + 1;
  hi += (hi - lo) * 0.04;
  const everyX = curves.flatMap((c) => c.x ?? []).concat(x);
  const x0 = Math.min(...everyX);
  const x1 = Math.max(...everyX, x0 + 1);
  const sx = (v: number) => left + ((v - x0) / (x1 - x0)) * (width - left - right);
  const sy = (v: number) => top + (1 - (v - lo) / (hi - lo)) * (height - top - bottom);
  // Bands need not be in wavelength order.
  const inOrder = (at: number[]) => at.map((_, i) => i).sort((a, b) => at[a]! - at[b]!);
  const order = inOrder(x);

  const inNm = props.xLabel.includes('nm');
  /** The paths and points of one curve, over its own bands. */
  const drawn = (c: Curve) => {
    const xs = c.x ?? x;
    const by = inOrder(xs);
    const at = by.map((i) => xs[i]!);
    const values = by.map((i) => c.values[i] ?? null);
    const std = c.std && by.map((i) => c.std![i] ?? null);
    const runs = lineRuns(at, values, inNm);
    const line = runs
      .map((r) => r.map((i, n) => `${n ? 'L' : 'M'}${sx(at[i]!)},${sy(values[i]!)}`).join(''))
      .join('');
    const spread =
      std &&
      runs
        .map((r) => {
          const up = r.map((i) => `${sx(at[i]!)},${sy(values[i]! + (std[i] ?? 0))}`);
          const down = r.map((i) => `${sx(at[i]!)},${sy(values[i]! - (std[i] ?? 0))}`);
          return `M${up.join('L')}L${down.reverse().join('L')}Z`;
        })
        .join('');
    const step = Math.ceil(at.length / 9);
    const marks =
      at.length <= 40
        ? values.flatMap((v, i) => (v === null ? [] : [i]))
        : c.marked
          ? values.flatMap((v, i) => (v !== null && i % step === c.slot % step ? [i] : []))
          : // Too many to mark each; a band that no line reaches still has to be seen.
            runs.filter((r) => r.length === 1).map((r) => r[0]!);
    return { line, spread, marks: marks.map((i) => ({ x: at[i]!, y: values[i]!, key: by[i]! })) };
  };
  /** The band of a curve nearest to the chart's band, and its value there. */
  const at = (c: Curve, band: number) => {
    const i = c.x ? nearestBand(c.x, x[band]!) : band;
    return { value: c.values[i] ?? null, std: c.std?.[i] ?? null };
  };

  const pick = (clientX: number) => {
    const rect = box.current!.getBoundingClientRect();
    const v = x0 + ((clientX - rect.left - left) / (width - left - right)) * (x1 - x0);
    return nearestBand(x, v);
  };
  const key = (event: KeyboardEvent) => {
    const at = order.indexOf(hover ?? order[0]!);
    if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
      const next = at + (event.key === 'ArrowRight' ? 1 : -1);
      setHover(order[Math.min(order.length - 1, Math.max(0, next))]);
    } else if (event.key === 'Enter' && hover !== undefined) props.onBand(hover);
    else return;
    event.preventDefault();
  };
  const band = hover !== undefined && hover < x.length ? hover : undefined;

  return (
    <div
      ref={box}
      className="chart"
      tabIndex={0}
      role="group"
      aria-label={`Spectrum chart. Left and right arrows read values, Enter shows that band.`}
      onKeyDown={key}
      onBlur={() => setHover(undefined)}
    >
      <svg width={width} height={height} role="img" aria-label="Spectra">
        {ticks(lo, hi, Math.max(2, (height - top - bottom) / 40)).map((t) => (
          <g key={t}>
            <line className="grid" x1={left} x2={width - right} y1={sy(t)} y2={sy(t)} />
            <text x={left - 6} y={sy(t) + 4} textAnchor="end">
              {format(t, 3)}
            </text>
          </g>
        ))}
        {ticks(x0, x1, Math.max(2, (width - left) / 60)).map((t) => (
          <g key={t}>
            <line className="grid" x1={sx(t)} x2={sx(t)} y1={top} y2={height - bottom} />
            <text x={sx(t)} y={height - bottom + 14} textAnchor="middle">
              {t}
            </text>
          </g>
        ))}
        {x.length <= 60 &&
          x.map((v, i) => (
            <line
              key={i}
              className="band"
              x1={sx(v)}
              x2={sx(v)}
              y1={height - bottom}
              y2={height - bottom - 6}
            />
          ))}
        <text
          className="axis-label"
          x={(left + width - right) / 2}
          y={height - 6}
          textAnchor="middle"
        >
          {props.xLabel}
        </text>
        <text
          className="axis-label"
          transform={`translate(13,${(top + height - bottom) / 2}) rotate(-90)`}
          textAnchor="middle"
        >
          {props.unit}
        </text>
        {props.shown.map((b, i) => (
          <line
            key={i}
            className={`shown c${props.shown.length === 3 ? i : 'grey'}`}
            x1={sx(x[b] ?? x0)}
            x2={sx(x[b] ?? x0)}
            y1={top}
            y2={height - bottom}
          />
        ))}
        {curves.map((c) => {
          const d = drawn(c);
          return (
            <g key={c.id} data-curve={c.name}>
              {d.spread && <path d={d.spread} fill={c.color} opacity={0.18} />}
              <path
                d={d.line}
                fill="none"
                stroke={c.color}
                strokeWidth={1.75}
                strokeDasharray={c.dash ?? DASHES[c.slot % DASHES.length]}
              />
              {d.marks.map((m) => (
                <Point
                  key={m.key}
                  shape={shapeOf(c.slot)}
                  x={sx(m.x)}
                  y={sy(m.y)}
                  color={c.color}
                  hollow={c.approx}
                />
              ))}
            </g>
          );
        })}
        {band !== undefined && (
          <line
            className="hair"
            x1={sx(x[band]!)}
            x2={sx(x[band]!)}
            y1={top}
            y2={height - bottom}
          />
        )}
        <rect
          x={left}
          y={top}
          width={Math.max(0, width - left - right)}
          height={Math.max(0, height - top - bottom)}
          fill="transparent"
          onPointerMove={(e) => setHover(pick(e.clientX))}
          onPointerLeave={() => setHover(undefined)}
          onClick={(e) => props.onBand(pick(e.clientX))}
        />
      </svg>
      {band !== undefined && (
        <div
          className="tooltip"
          role="status"
          style={
            sx(x[band]!) > width / 2
              ? { right: width - sx(x[band]!) + 10 }
              : { left: sx(x[band]!) + 10 }
          }
        >
          <b>
            {format(x[band], 6)} {props.xLabel.includes('nm') ? 'nm' : ''}
          </b>
          {curves.map((c) => {
            const { value, std } = at(c, band);
            return (
              <div key={c.id}>
                <span className="swatch" style={{ background: c.color }} /> {c.label ?? c.name}{' '}
                {c.approx && value !== null && '≈'}
                {threeDigits(value)}
                {std !== null && value !== null && (
                  <span className="muted"> ± {format(std, 2)}</span>
                )}{' '}
                {value !== null && props.unit}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
