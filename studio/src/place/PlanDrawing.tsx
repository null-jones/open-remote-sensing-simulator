/** The plan of a map with the box on it: north is up, one drawing unit is a metre. */
import { memo, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';

import type { Schema } from '../api/client';
import { cornerTo, clampBox, keyed, type Box, type Limits } from './box';

type Plan = Schema<'MapPlan'>;

const FILLED = ['ground', 'parking', 'water', 'building'];
/** Drawn in this order: what is flat first, then lines, buildings and what stands. */
const ORDER = [
  'ground',
  'parking',
  'water',
  'path',
  'road',
  'building',
  'hedge',
  'wall',
  'tree_row',
  'tree',
  'standing',
];

/** One path for each kind, so that thousands of outlines are a handful of elements. */
const Outlines = memo(function Outlines({ plan }: { plan: Plan }) {
  const paths = useMemo(() => {
    const found = new Map<string, string[]>();
    for (const { kind, points_m } of plan.outlines) {
      const points = points_m.map(([x, y]) => `${x} ${-y!}`);
      const closed = FILLED.includes(kind) && points.length > 2;
      const d =
        points.length === 1 ? `M${points[0]}h0` : `M${points.join('L')}${closed ? 'Z' : ''}`;
      let of = found.get(kind);
      if (!of) found.set(kind, (of = []));
      of.push(d);
    }
    return ORDER.filter((kind) => found.has(kind)).map(
      (kind) => [kind, found.get(kind)!.join('')] as const,
    );
  }, [plan]);
  return (
    <>
      {paths.map(([kind, d]) => (
        <path key={kind} data-kind={kind} d={d} />
      ))}
    </>
  );
});

const CORNERS = [
  [-1, 1],
  [1, 1],
  [1, -1],
  [-1, -1],
] as const;

type Drag = { box: Box; from: DOMPoint; corner?: readonly [number, number] };

export function PlanDrawing(props: {
  plan: Plan;
  box: Box;
  limits: Limits;
  /** Read after the name of the box: what it holds. */
  describedBy: string;
  /** Without it the box stays where it is. */
  onBox?: (box: Box) => void;
}) {
  const { plan, box, limits, onBox } = props;
  // The window of the map, widened where the box reaches past it; held still while dragged.
  const [w, s, e, n] = plan.window_m as [number, number, number, number];
  const wide = [
    Math.min(w, box.east - box.width / 2 - 10),
    Math.min(s, box.north - box.height / 2 - 10),
    Math.max(e, box.east + box.width / 2 + 10),
    Math.max(n, box.north + box.height / 2 + 10),
  ];
  const [still, setStill] = useState<number[]>();
  const [west, south, east, north] = (still ?? wide) as [number, number, number, number];
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<Drag>(undefined);
  /** The pointer in metres east and north. */
  const at = (event: PointerEvent) => {
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(
      svg.current!.getScreenCTM()!.inverse(),
    );
    return new DOMPoint(point.x, -point.y);
  };
  const down = (event: PointerEvent, corner?: readonly [number, number]) => {
    if (!onBox || event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    svg.current!.setPointerCapture(event.pointerId);
    drag.current = { box, from: at(event), corner };
    setStill(wide);
  };
  const move = (event: PointerEvent) => {
    const held = drag.current;
    if (!held || !onBox) return;
    const now = at(event);
    onBox(
      held.corner
        ? cornerTo(held.box, held.corner, [now.x, now.y], limits)
        : clampBox(
            {
              ...held.box,
              east: held.box.east + now.x - held.from.x,
              north: held.box.north + now.y - held.from.y,
            },
            limits,
          ),
    );
  };
  const up = () => {
    drag.current = undefined;
    setStill(undefined);
  };
  const key = (event: KeyboardEvent) => {
    const next = !event.ctrlKey && !event.metaKey && keyed(box, event.key, event.shiftKey, limits);
    if (!next || !onBox) return;
    event.preventDefault();
    onBox(next);
  };
  const left = box.east - box.width / 2;
  const top = -box.north - box.height / 2;
  return (
    <svg
      ref={svg}
      className="place-plan"
      data-ui-picture
      viewBox={`${west} ${-north} ${east - west} ${north - south}`}
      onPointerMove={move}
      onPointerUp={up}
      onPointerCancel={up}
    >
      <g className="place-outlines" aria-hidden="true">
        <Outlines plan={plan} />
      </g>
      <g
        className="place-box"
        data-fixed={onBox ? undefined : true}
        tabIndex={onBox ? 0 : undefined}
        role={onBox ? 'application' : 'img'}
        aria-label={onBox ? 'Box on the map: arrows move it, plus and minus size it' : 'Box'}
        aria-describedby={props.describedBy}
        onKeyDown={key}
      >
        <rect
          x={left}
          y={top}
          width={box.width}
          height={box.height}
          onPointerDown={(e) => down(e)}
        />
        {onBox &&
          CORNERS.map(([sx, sy]) => (
            // a dot of the same size on screen at any scale
            <path
              key={`${sx}${sy}`}
              data-corner={`${sx},${sy}`}
              d={`M${box.east + (sx * box.width) / 2} ${-(box.north + (sy * box.height) / 2)}h0`}
              onPointerDown={(e) => down(e, [sx, sy])}
            />
          ))}
      </g>
    </svg>
  );
}
