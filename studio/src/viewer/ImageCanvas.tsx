import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';

import {
  drawnSize,
  fit,
  inside,
  rectFrom,
  reveal,
  toPixel,
  zoomAt,
  type Rect,
  type Size,
  type View,
} from './math';
import { placeLabel, type Box } from './labels';
import type { Shape } from './shapes';

export interface Mark extends Rect {
  id: string;
  label: string;
  /** A colour, or a custom property as `var(--x)`, read where the picture is drawn. */
  color: string;
  area: boolean;
  /** The outline of a pixel's mark; an area is always a rectangle. */
  shape?: Shape;
}

export type Tool = 'inspect' | 'pan';

export interface Picture {
  bitmap: ImageBitmap;
  /** Source pixels per bitmap pixel along each side. */
  downsample: number;
}

/** Diagonal stripes, drawn under the image so that pixels without data are not taken for black. */
function hatch(g: CanvasRenderingContext2D): CanvasPattern | null {
  const style = getComputedStyle(document.documentElement);
  const tile = document.createElement('canvas');
  tile.width = tile.height = 8;
  const t = tile.getContext('2d')!;
  t.fillStyle = style.getPropertyValue('--nodata-a');
  t.fillRect(0, 0, 8, 8);
  t.strokeStyle = style.getPropertyValue('--nodata-b');
  t.lineWidth = 2;
  t.beginPath();
  for (const offset of [-8, 0, 8]) {
    t.moveTo(offset, 8);
    t.lineTo(offset + 8, 0);
  }
  t.stroke();
  return g.createPattern(tile, 'repeat');
}

/** Redraw when the theme changes. */
function useTheme() {
  const [theme, setTheme] = useState(document.documentElement.dataset['theme']);
  useEffect(() => {
    const observer = new MutationObserver(() =>
      setTheme(document.documentElement.dataset['theme']),
    );
    observer.observe(document.documentElement, { attributeFilter: ['data-theme'] });
    return () => observer.disconnect();
  }, []);
  return theme;
}

interface Props {
  image: Size;
  picture: Picture | undefined;
  overlay: Picture | undefined;
  opacity: number;
  marks: Mark[];
  tool: Tool;
  onSelect: (rect: Rect, area: boolean, add: boolean) => void;
  onHover: (pixel: { row: number; col: number } | null) => void;
  view: View | null;
  /** `fitted`: the view follows the size of the stage and was not chosen by hand. */
  onView: (view: View, fitted?: boolean) => void;
  onSize?: (size: Size) => void;
  /** The view comes from outside and already follows the stage: neither fit nor recentre. */
  anchored?: boolean;
  /** The person asked for the fitted view by the keyboard. */
  onFit?: () => void;
}

type Drag =
  | { kind: 'pan'; x: number; y: number }
  | { kind: 'area'; from: { row: number; col: number }; x: number; y: number; moved: boolean };

export function ImageCanvas(props: Props) {
  const { image, view, onView, onSize, anchored } = props;
  useTheme();
  const stage = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState<Size>({ width: 0, height: 0 });
  const [band, setBand] = useState<Rect>();
  const [cursor, setCursor] = useState<{ row: number; col: number }>();
  const [anchor, setAnchor] = useState<{ row: number; col: number }>();
  // The dashed pixel cursor belongs to the keyboard: a click has its own numbered mark.
  const [keyboard, setKeyboard] = useState(false);
  const [space, setSpace] = useState(false);
  const drag = useRef<Drag>(null);
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const latest = useRef({ view, size });
  latest.current = { view, size };

  const sized = useRef(onSize);
  sized.current = onSize;
  useEffect(() => {
    const element = stage.current!;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry!.contentRect;
      setSize({ width, height });
      sized.current?.({ width, height });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  // Follow the stage while the view is still the fitted one, so a resize keeps it centred.
  const fitted = useRef<View>(null);
  const lastSize = useRef(size);
  useEffect(() => {
    // A view chosen by hand keeps the same place in the middle when the stage changes size.
    const before = lastSize.current;
    lastSize.current = size;
    const { view: now } = latest.current;
    if (anchored || !now || now === fitted.current || before.width === 0 || before === size) return;
    onView({
      ...now,
      x: now.x + (size.width - before.width) / 2,
      y: now.y + (size.height - before.height) / 2,
    });
  }, [size, onView, anchored]);
  useEffect(() => {
    if (anchored || size.width === 0 || (view && view !== fitted.current)) return;
    const next = fit(image, size);
    if (view && next.scale === view.scale && next.x === view.x && next.y === view.y) return;
    fitted.current = next;
    onView(next, true);
  }, [view, size, image, onView, anchored]);

  useEffect(() => {
    const element = canvas.current!;
    const ratio = window.devicePixelRatio || 1;
    element.width = Math.round(size.width * ratio);
    element.height = Math.round(size.height * ratio);
  }, [size]);

  useEffect(() => {
    const element = canvas.current!;
    const g = element.getContext('2d');
    if (!g || !view) return;
    const frame = requestAnimationFrame(() => {
      const ratio = window.devicePixelRatio || 1;
      g.setTransform(ratio, 0, 0, ratio, 0, 0);
      g.clearRect(0, 0, size.width, size.height);
      const w = image.width * view.scale;
      const h = image.height * view.scale;
      // Clipped to the image: the last block of a downsampled row or column may be partial.
      const draw = (picture: Picture, smooth: boolean) => {
        const at = drawnSize(picture.bitmap, picture.downsample, view.scale);
        g.imageSmoothingEnabled = smooth;
        g.drawImage(picture.bitmap, view.x, view.y, at.width, at.height);
      };
      if (props.picture) {
        g.save();
        g.beginPath();
        g.rect(view.x, view.y, w, h);
        g.clip();
        const stripes = hatch(g);
        if (stripes) {
          g.fillStyle = stripes;
          g.fillRect(view.x, view.y, w, h);
        }
        draw(props.picture, view.scale * props.picture.downsample < 1);
        if (props.overlay) {
          g.globalAlpha = props.opacity;
          draw(props.overlay, false);
        }
        g.restore();
      }
      // A mark has its pin's colour, as the chart and the table have, over a rim of the theme's
      // ground, which is what that colour was chosen against.
      const styles = getComputedStyle(element);
      const resolved = (color: string) =>
        color.startsWith('var(') ? styles.getPropertyValue(color.slice(4, -1)).trim() : color;
      const ground = resolved('var(--ui-bg)');
      const dark = 'rgb(0 0 0 / 0.75)';
      const outline = (
        rect: Rect,
        color: string,
        dash: number[] = [],
        shape: Shape = 'square',
        rim = dark,
      ) => {
        const x = view.x + rect.col * view.scale;
        const y = view.y + rect.row * view.scale;
        const cw = Math.max(rect.cols * view.scale, 1);
        const ch = Math.max(rect.rows * view.scale, 1);
        const min = 9;
        const bx = x - Math.max(0, min - cw) / 2;
        const by = y - Math.max(0, min - ch) / 2;
        g.setLineDash(dash);
        const w = Math.max(cw, min);
        const h = Math.max(ch, min);
        const path = new Path2D();
        // Round and diamond marks stand a little outside the pixel, to be seen at any zoom.
        const out = shape === 'square' ? 0 : 3;
        const [mx, my, rx, ry] = [bx + w / 2, by + h / 2, w / 2 + out, h / 2 + out];
        if (shape === 'circle') path.ellipse(mx, my, rx, ry, 0, 0, 2 * Math.PI);
        else if (shape === 'diamond') {
          path.moveTo(mx, my - ry - 2);
          path.lineTo(mx + rx + 2, my);
          path.lineTo(mx, my + ry + 2);
          path.lineTo(mx - rx - 2, my);
          path.closePath();
        } else path.rect(bx, by, w, h);
        g.lineWidth = 4;
        g.strokeStyle = rim;
        g.stroke(path);
        g.lineWidth = 2;
        g.strokeStyle = color;
        g.stroke(path);
        g.setLineDash([]);
        return { x: bx - out, y: by - out, width: w + 2 * out, height: h + 2 * out };
      };
      g.font = '600 13px system-ui, sans-serif';
      const drawn = props.marks.map((mark) => ({
        mark,
        around: outline(mark, resolved(mark.color), [], mark.area ? 'square' : mark.shape, ground),
      }));
      const taken: Box[] = drawn.map((d) => d.around);
      for (const { mark, around } of drawn) {
        const at = placeLabel(around, g.measureText(mark.label).width + 8, 16, taken);
        taken.push(at);
        g.fillStyle = resolved(mark.color);
        g.fillRect(at.x, at.y, at.width, at.height);
        g.fillStyle = ground;
        g.fillText(mark.label, at.x + 4, at.y + 12);
      }
      if (band) outline(band, '#fff', [5, 3]);
      if (keyboard && cursor) {
        const rect = anchor ? rectFrom(anchor, cursor, image) : { ...cursor, rows: 1, cols: 1 };
        outline(rect, '#fff', [3, 2]);
      }
    });
    return () => cancelAnimationFrame(frame);
  });

  const local = (event: { clientX: number; clientY: number }) => {
    const box = stage.current!.getBoundingClientRect();
    return { x: event.clientX - box.left, y: event.clientY - box.top };
  };

  // React attaches wheel listeners as passive, so zooming needs its own.
  useEffect(() => {
    const element = stage.current!;
    const wheel = (event: WheelEvent) => {
      const { view: now } = latest.current;
      if (!now) return;
      event.preventDefault();
      const p = local(event);
      const unit = event.deltaMode === 1 ? 16 : 1;
      const speed = event.ctrlKey ? 0.01 : 0.0015;
      if (event.shiftKey)
        onView({ ...now, x: now.x - (event.deltaX || event.deltaY) * unit, y: now.y });
      else onView(zoomAt(now, Math.exp(-event.deltaY * unit * speed), p.x, p.y));
    };
    element.addEventListener('wheel', wheel, { passive: false });
    return () => element.removeEventListener('wheel', wheel);
  }, [onView]);

  const down = (event: PointerEvent) => {
    if (!view) return;
    const p = local(event);
    event.currentTarget.setPointerCapture(event.pointerId);
    pointers.current.set(event.pointerId, p);
    stage.current!.focus({ preventScroll: true });
    setKeyboard(false);
    if (pointers.current.size > 1) {
      drag.current = null;
      setBand(undefined);
      return;
    }
    const pan =
      props.tool === 'pan' ||
      space ||
      event.button === 1 ||
      event.button === 2 ||
      // A finger pans; a tap still reads a spectrum.
      event.pointerType === 'touch';
    if (pan && event.pointerType !== 'touch') drag.current = { kind: 'pan', ...p };
    else if (event.pointerType === 'touch')
      drag.current = { kind: 'area', from: toPixel(view, p.x, p.y), ...p, moved: false };
    else drag.current = { kind: 'area', from: toPixel(view, p.x, p.y), ...p, moved: false };
  };

  const move = (event: PointerEvent) => {
    if (!view) return;
    const p = local(event);
    const at = toPixel(view, p.x, p.y);
    props.onHover(inside(at, image) ? at : null);
    const previous = pointers.current.get(event.pointerId);
    if (!previous) return;
    if (pointers.current.size === 2) {
      const [a, b] = [...pointers.current.values()];
      const before = Math.hypot(a!.x - b!.x, a!.y - b!.y);
      pointers.current.set(event.pointerId, p);
      const [c, d] = [...pointers.current.values()];
      const after = Math.hypot(c!.x - d!.x, c!.y - d!.y);
      const zoomed = zoomAt(
        view,
        before ? after / before : 1,
        (c!.x + d!.x) / 2,
        (c!.y + d!.y) / 2,
      );
      onView({
        ...zoomed,
        x: zoomed.x + (p.x - previous.x) / 2,
        y: zoomed.y + (p.y - previous.y) / 2,
      });
      return;
    }
    pointers.current.set(event.pointerId, p);
    const d = drag.current;
    if (!d) return;
    if (d.kind === 'pan') {
      onView({ ...view, x: view.x + p.x - previous.x, y: view.y + p.y - previous.y });
      return;
    }
    d.moved ||= Math.hypot(p.x - d.x, p.y - d.y) > 5;
    if (!d.moved) return;
    if (event.pointerType === 'touch') {
      onView({ ...view, x: view.x + p.x - previous.x, y: view.y + p.y - previous.y });
    } else setBand(rectFrom(d.from, at, image));
  };

  const up = (event: PointerEvent) => {
    pointers.current.delete(event.pointerId);
    const d = drag.current;
    drag.current = null;
    setBand(undefined);
    if (!view || d?.kind !== 'area' || event.type === 'pointercancel') return;
    const p = local(event);
    const at = toPixel(view, p.x, p.y);
    const add = event.shiftKey || event.metaKey || event.ctrlKey;
    if (d.moved) {
      if (event.pointerType !== 'touch') props.onSelect(rectFrom(d.from, at, image), true, add);
    } else if (inside(at, image)) {
      setCursor(at);
      setAnchor(undefined);
      props.onSelect({ ...at, rows: 1, cols: 1 }, false, add);
    }
  };

  const key = (event: KeyboardEvent) => {
    if (!view) return;
    const centre = { x: size.width / 2, y: size.height / 2 };
    const here = cursor ?? {
      row: Math.floor(image.height / 2),
      col: Math.floor(image.width / 2),
    };
    const stride = event.shiftKey ? 10 : 1;
    const moves: Record<string, [number, number]> = {
      ArrowUp: [-stride, 0],
      ArrowDown: [stride, 0],
      ArrowLeft: [0, -stride],
      ArrowRight: [0, stride],
    };
    const pans: Record<string, [number, number]> = {
      w: [0, 80],
      s: [0, -80],
      a: [80, 0],
      d: [-80, 0],
    };
    if (moves[event.key]) {
      const [dr, dc] = moves[event.key]!;
      const next = {
        row: Math.min(image.height - 1, Math.max(0, here.row + dr)),
        col: Math.min(image.width - 1, Math.max(0, here.col + dc)),
      };
      setCursor(next);
      props.onHover(next);
      onView(reveal(view, next.row, next.col, size));
    } else if (pans[event.key.toLowerCase()] && !event.metaKey && !event.ctrlKey) {
      const [x, y] = pans[event.key.toLowerCase()]!;
      onView({ ...view, x: view.x + x, y: view.y + y });
    } else if (event.key === '+' || event.key === '=')
      onView(zoomAt(view, 1.25, centre.x, centre.y));
    else if (event.key === '-' || event.key === '_') onView(zoomAt(view, 0.8, centre.x, centre.y));
    else if (event.key === '0') {
      fitted.current = fit(image, size);
      onView(fitted.current, true);
      props.onFit?.();
    } else if (event.key === '1') onView(zoomAt(view, 1 / view.scale, centre.x, centre.y));
    else if (event.key === 'r') setAnchor(anchor ? undefined : here);
    else if (event.key === 'Escape') setAnchor(undefined);
    else if (event.key === 'Enter') {
      setCursor(here);
      if (anchor) props.onSelect(rectFrom(anchor, here, image), true, event.shiftKey);
      else props.onSelect({ ...here, rows: 1, cols: 1 }, false, event.shiftKey);
      setAnchor(undefined);
    } else if (event.key === ' ') setSpace(true);
    else return;
    setKeyboard(true);
    event.preventDefault();
  };

  return (
    <div
      ref={stage}
      className={`stage ${props.tool === 'pan' || space ? 'panning' : ''}`}
      tabIndex={0}
      role="application"
      aria-label="Image. Arrow keys move the pixel cursor, Enter reads its spectrum, Shift and Enter adds it, R starts a region."
      data-scale={view?.scale}
      data-x={view?.x}
      data-y={view?.y}
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={up}
      onPointerCancel={up}
      onPointerLeave={() => props.onHover(null)}
      onContextMenu={(e) => e.preventDefault()}
      onDoubleClick={(e) => {
        if (props.tool !== 'pan' || !view) return;
        const p = local(e);
        onView(zoomAt(view, 2, p.x, p.y));
      }}
      onKeyDown={key}
      onKeyUp={(e) => e.key === ' ' && setSpace(false)}
      onFocus={(e) => setKeyboard(e.currentTarget.matches(':focus-visible'))}
      onBlur={() => {
        setKeyboard(false);
        setSpace(false);
      }}
    >
      <canvas ref={canvas} />
    </div>
  );
}
