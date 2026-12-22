// Where each object of a scene document is written, and the way between the editor and the view.
import { yamlLanguage } from '@codemirror/lang-yaml';

export interface Entry {
  id: string;
  /** First and last line of the entry, counted from 1. */
  from: number;
  to: number;
}

const unquote = (text: string) => text.replace(/^["']|["']$/g, '');

/** The entries of `objects`, `scatter` and `ground`, in block, flow or JSON form. */
export function entries(text: string): Entry[] {
  const starts = [0];
  for (let i = text.indexOf('\n'); i >= 0; i = text.indexOf('\n', i + 1)) starts.push(i + 1);
  const line = (position: number) => {
    let low = 0;
    let high = starts.length - 1;
    while (low < high) {
      const middle = (low + high + 1) >> 1;
      if (starts[middle]! <= position) low = middle;
      else high = middle - 1;
    }
    return low + 1;
  };
  const found: Entry[] = [];
  const tree = yamlLanguage.parser.parse(text);
  const cursor = tree.cursor();
  const path: string[] = [];
  const visit = () => {
    const name = cursor.name;
    let pushed = false;
    if (name === 'Pair') {
      const node = cursor.node;
      const key = node.getChild('Key');
      const id = key ? unquote(text.slice(key.from, key.to)) : '';
      const inside = path.length === 1 && (path[0] === 'objects' || path[0] === 'scatter');
      if (inside || (path.length === 0 && id === 'ground'))
        found.push({ id, from: line(node.from), to: line(Math.max(node.to - 1, node.from)) });
      path.push(id);
      pushed = true;
    }
    if (path.length < 3 && cursor.firstChild()) {
      do visit();
      while (cursor.nextSibling());
      cursor.parent();
    }
    if (pushed) path.pop();
  };
  visit();
  return found;
}

/** The object written at a line (ground included), if any. */
export function entryAt(text: string, line: number): string | undefined {
  return entries(text).find((e) => e.from <= line && line <= e.to)?.id;
}

/** The line of an object; a scattered copy `cars-0003` is written by its entry `cars`. */
export function lineOf(text: string, id: string): number | undefined {
  const all = entries(text);
  const found = all.find((e) => e.id === id) ?? all.find((e) => e.id === id.replace(/-\d+$/, ''));
  return found?.from;
}
