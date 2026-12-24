/** The plan of a map with the box on it: north is up, one drawing unit is a metre. */
import {
  memo,
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from 'react';

import type { Schema } from '../api/client';
import { cornerTo, clampBox, keyed, type Box, type Limits } from './box';
import { zoomed, type View } from './view';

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

/** A wide unseen line along each named street, so that the pointer finds its name. */
const Names = memo(function Names({ plan }: { plan: Plan }) {
  const paths = useMemo(() => {
    const found = new Map<string, string>();
    for (const { name, points_m } of plan.outlines)
      if (name && points_m.length > 1)
        found.set(
          name,
          `${found.get(name) ?? ''}M${points_m.map(([x, y]) => `${x} ${-y!}`).join('L')}`,
        );
    return [...found];
  }, [plan]);
  return (
    <g className="place-names">
      {paths.map(([name, d]) => (
        <path key={name} data-name={name} d={d} />
      ))}
    </g>
  );
});

const CORNERS = [
  [-1, 1],
  [1, 1],
  [1, -1],
  [-1, -1],
] as const;

type Drag = { box: Box; from: DOMPoint; corner?: readonly [number, number] };
type Pan = { view: View; x: number; y: number; scale: number };

export function PlanDrawing(props: {
  plan: Plan;
  box: Box;
  limits: Limits;
  view: View;
  /** Most metres across that the view takes: the whole map. */
  widest: number;
  onView: (view: View) => void;
  /** Read after the name of the box: what it holds. */
  describedBy: string;
  /** Without them the box stays where it is. A drag does not move the view, a key may. */
  onDrag?: (box: Box) => void;
  onBox?: (box: Box) => void;
}) {
  const { plan, box, limits, view, widest, onView, onBox, onDrag } = props;
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<Drag>(undefined);
  const pan = useRef<Pan>(undefined);
  const [street, setStreet] = useState<string>();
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
  };
  const grab = (event: PointerEvent) => {
    if (event.button !== 0) return;
    event.preventDefault();
    svg.current!.focus();
    svg.current!.setPointerCapture(event.pointerId);
    pan.current = {
      view,
      x: event.clientX,
      y: event.clientY,
      scale: svg.current!.getScreenCTM()!.a,
    };
  };
  const move = (event: PointerEvent) => {
    const seen = pan.current;
    if (seen) {
      onView({
        ...seen.view,
        east: seen.view.east - (event.clientX - seen.x) / seen.scale,
        north: seen.view.north + (event.clientY - seen.y) / seen.scale,
      });
      return;
    }
    const held = drag.current;
    if (!held || !onDrag) return;
    const now = at(event);
    onDrag(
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
    pan.current = undefined;
  };
  // Not React's own handler, which may not keep the page from scrolling.
  const wheel = useRef<(event: WheelEvent) => void>(undefined);
  wheel.current = (event: WheelEvent) => {
    event.preventDefault();
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(
      svg.current!.getScreenCTM()!.inverse(),
    );
    onView(zoomed(view, Math.exp(event.deltaY * 0.002), widest, point.x, -point.y));
  };
  useEffect(() => {
    const element = svg.current!;
    const turn = (event: WheelEvent) => wheel.current!(event);
    element.addEventListener('wheel', turn, { passive: false });
    return () => element.removeEventListener('wheel', turn);
  }, []);
  /** Keys on the box move the box; keys on the map move the view. */
  const key = (event: KeyboardEvent) => {
    const next = !event.ctrlKey && !event.metaKey && keyed(box, event.key, event.shiftKey, limits);
    if (!next || !onBox) return;
    event.preventDefault();
    event.stopPropagation();
    onBox(next);
  };
  const look = (event: KeyboardEvent) => {
    if (event.ctrlKey || event.metaKey) return;
    const by = view.span / 8;
    const to: Record<string, View> = {
      ArrowLeft: { ...view, east: view.east - by },
      ArrowRight: { ...view, east: view.east + by },
      ArrowUp: { ...view, north: view.north + by },
      ArrowDown: { ...view, north: view.north - by },
      '+': zoomed(view, 1 / 1.5, widest),
      '=': zoomed(view, 1 / 1.5, widest),
      '-': zoomed(view, 1.5, widest),
    };
    if (to[event.key]) onView(to[event.key]!);
    else if (event.key === 'Enter' && onBox)
      onBox(clampBox({ ...box, east: view.east, north: view.north }, limits));
    else return;
    event.preventDefault();
  };
  const left = box.east - box.width / 2;
  const top = -box.north - box.height / 2;
  return (
    <>
      <svg
        ref={svg}
        className="place-plan"
        data-ui-picture
        tabIndex={0}
        role="application"
        aria-label="Map: arrows pan, plus and minus zoom, Enter brings the box here"
        viewBox={`${view.east - view.span / 2} ${-view.north - view.span / 2} ${view.span} ${view.span}`}
        onPointerDown={grab}
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={up}
        onPointerOver={(e) => setStreet((e.target as SVGElement).dataset['name'])}
        onPointerLeave={() => setStreet(undefined)}
        onKeyDown={look}
        onDoubleClick={(e) => {
          if (!onBox) return;
          const point = new DOMPoint(e.clientX, e.clientY).matrixTransform(
            svg.current!.getScreenCTM()!.inverse(),
          );
          onBox(clampBox({ ...box, east: point.x, north: -point.y }, limits));
        }}
      >
        <g className="place-outlines" aria-hidden="true">
          <Outlines plan={plan} />
          <Names plan={plan} />
        </g>
        <g
          className="place-box"
          data-fixed={onBox ? undefined : true}
          data-small={box.width < view.span * 0.06 || undefined}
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
      {street && <span className="place-street">{street}</span>}
    </>
  );
}
