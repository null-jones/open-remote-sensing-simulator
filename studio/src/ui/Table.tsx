import { useEffect, useRef, useState, type ReactNode } from 'react';

import { unitText } from './numbers';

export type Column<Row> = {
  id: string;
  name: string;
  /** In the heading, so that the cells hold bare numbers. */
  unit?: string;
  /** Numbers stand to the right, so that their digits line up. */
  number?: boolean;
  cell: (row: Row) => ReactNode;
};

/** Rows to compare. The first column names the row. A wide table scrolls inside its own frame. */
export function Table<Row>(props: {
  label: string;
  columns: readonly Column<Row>[];
  rows: readonly Row[];
  rowId: (row: Row) => string;
  current?: string;
  empty?: string;
}) {
  const frame = useRef<HTMLDivElement>(null);
  const [scrolls, setScrolls] = useState(false);
  useEffect(() => {
    const element = frame.current!;
    const observer = new ResizeObserver(() =>
      setScrolls(
        element.scrollWidth > element.clientWidth || element.scrollHeight > element.clientHeight,
      ),
    );
    observer.observe(element);
    observer.observe(element.firstElementChild!);
    return () => observer.disconnect();
  }, []);
  // A frame that scrolls must be reachable by keyboard.
  const reach = scrolls ? { tabIndex: 0, role: 'region', 'aria-label': props.label } : {};
  return (
    <div ref={frame} className="ui-table" {...reach}>
      <table>
        <caption className="ui-sr">{props.label}</caption>
        <thead>
          <tr>
            {props.columns.map((c) => (
              <th key={c.id} scope="col" data-number={c.number || undefined}>
                {c.name}
                {c.unit && <span className="ui-unit">{unitText(c.unit)}</span>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {props.rows.map((row) => {
            const id = props.rowId(row);
            return (
              <tr key={id} aria-current={id === props.current || undefined}>
                {props.columns.map((c, i) => {
                  const Cell = i === 0 ? 'th' : 'td';
                  return (
                    <Cell
                      key={c.id}
                      scope={i === 0 ? 'row' : undefined}
                      data-number={c.number || undefined}
                    >
                      {c.cell(row)}
                    </Cell>
                  );
                })}
              </tr>
            );
          })}
          {props.rows.length === 0 && (
            <tr>
              <td colSpan={props.columns.length}>{props.empty ?? 'Nothing yet'}</td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}
