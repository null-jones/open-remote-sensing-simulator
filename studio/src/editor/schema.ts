/** What a JSON Schema allows at a position in a YAML text that may still be incomplete. */

export interface SchemaNode {
  $ref?: string;
  $defs?: Record<string, SchemaNode>;
  properties?: Record<string, SchemaNode>;
  additionalProperties?: SchemaNode | boolean;
  items?: SchemaNode;
  oneOf?: SchemaNode[];
  anyOf?: SchemaNode[];
  allOf?: SchemaNode[];
  enum?: unknown[];
  const?: unknown;
  type?: string | string[];
  required?: string[];
  description?: string;
  title?: string;
  default?: unknown;
}

export interface Context {
  /** Keys leading to the mapping that holds the cursor. */
  path: string[];
  /** Set when the cursor is after `key:`: we complete that key's value. */
  valueFor?: string;
  /** Keys and scalar values already in the same mapping. */
  siblings: Map<string, string>;
  /** What has been typed of the word being completed. */
  word: string;
}

const KEY = /^(\s*)(?:- +)?([A-Za-z0-9_.-]+)\s*:(.*)$/;
const indentOf = (line: string) => line.length - line.replace(/^[ -]+/, '').length;
const unquote = (v: string) => v.trim().replace(/^["']|["']$/g, '');

/** Split `a: 1, b: {c: 2}` at commas that are not inside brackets. */
function splitFlow(body: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < body.length; i += 1) {
    const c = body[i];
    if (c === '{' || c === '[') depth += 1;
    else if (c === '}' || c === ']') depth -= 1;
    else if (c === ',' && depth === 0) {
      parts.push(body.slice(start, i));
      start = i + 1;
    }
  }
  parts.push(body.slice(start));
  return parts;
}

export function contextAt(text: string, offset: number): Context | null {
  const before = text.slice(0, offset).split('\n');
  const current = before.pop() ?? '';
  if (current.includes('#')) return null;

  // Braces still open on this line are flow mappings the cursor is inside.
  const open: number[] = [];
  for (let i = 0; i < current.length; i += 1) {
    if (current[i] === '{') open.push(i);
    else if (current[i] === '}') open.pop();
  }

  const flow = open.length > 0;
  const lineHead = flow ? current.slice(0, open[0]) : current;
  const indent = flow || current.trim() ? indentOf(current) : current.length;

  const path: string[] = [];
  let level = indent;
  for (let i = before.length - 1; i >= 0 && level > 0; i -= 1) {
    const line = before[i] ?? '';
    const match = KEY.exec(line);
    if (!line.trim() || !match) continue;
    if (indentOf(line) < level) {
      path.unshift(match[2]!);
      level = indentOf(line);
    }
  }

  const siblings = new Map<string, string>();
  let segment = current;
  if (flow) {
    const headKey = KEY.exec(lineHead)?.[2];
    if (headKey) path.push(headKey);
    for (let n = 0; n < open.length; n += 1) {
      const from = open[n]! + 1;
      const to = open[n + 1];
      if (to !== undefined) {
        const key = /([A-Za-z0-9_.-]+)\s*:\s*$/.exec(current.slice(from, to))?.[1];
        if (key) path.push(key);
      }
    }
    const rest = text.slice(offset).split('\n')[0] ?? '';
    const whole = current.slice(open[open.length - 1]! + 1) + rest.split('}')[0];
    for (const part of splitFlow(whole)) {
      const [k, ...v] = part.split(':');
      if (v.length) siblings.set(k!.trim(), unquote(v.join(':')));
    }
    segment = splitFlow(current.slice(open[open.length - 1]! + 1)).pop() ?? '';
  } else {
    const all = text.split('\n');
    const here = before.length;
    for (const step of [-1, 1]) {
      for (let i = here + step; i >= 0 && i < all.length; i += step) {
        const line = all[i] ?? '';
        if (!line.trim()) continue;
        if (indentOf(line) < indent) break;
        const match = indentOf(line) === indent ? KEY.exec(line) : null;
        if (match) siblings.set(match[2]!, unquote(match[3]!.split(' #')[0]!));
      }
    }
  }

  const value = /^\s*(?:- +)?([A-Za-z0-9_.-]+)\s*:\s*([^\s:]*)$/.exec(segment);
  if (value) return { path, valueFor: value[1]!, siblings, word: value[2]! };
  const key = /^\s*(?:- +)?([A-Za-z0-9_-]*)$/.exec(segment);
  if (key) return { path, siblings, word: key[1]! };
  return null;
}

/** Every concrete schema a node can stand for, unions narrowed by a sibling `type`. */
function expand(
  node: SchemaNode,
  root: SchemaNode,
  siblings?: Map<string, string>,
  depth = 0,
): SchemaNode[] {
  if (depth > 12) return [];
  if (node.$ref) {
    const target = root.$defs?.[node.$ref.replace('#/$defs/', '')];
    return target ? expand(target, root, siblings, depth + 1) : [];
  }
  // Beside `properties`, `anyOf` and `oneOf` only say which of them must be given.
  const union = node.properties ? undefined : (node.oneOf ?? node.anyOf);
  if (union) {
    let options = union.flatMap((o) => expand(o, root, siblings, depth + 1));
    const tag = siblings?.get('type');
    if (tag) {
      const matching = options.filter((o) => o.properties?.['type']?.const === tag);
      if (matching.length) options = matching;
    }
    return options.filter((o) => o.type !== 'null');
  }
  if (node.allOf) return node.allOf.flatMap((o) => expand(o, root, siblings, depth + 1));
  return [node];
}

function child(nodes: SchemaNode[], key: string): SchemaNode[] {
  return nodes.flatMap((n) => {
    const found =
      n.properties?.[key] ??
      (typeof n.additionalProperties === 'object' ? n.additionalProperties : n.items);
    return found ? [found] : [];
  });
}

export interface Suggestion {
  label: string;
  kind: 'key' | 'value';
  detail?: string;
  info?: string;
}

export function suggest(schema: SchemaNode, context: Context): Suggestion[] {
  let nodes = expand(schema, schema, context.path.length ? undefined : context.siblings);
  context.path.forEach((key, i) => {
    const last = i === context.path.length - 1;
    nodes = child(nodes, key).flatMap((n) =>
      expand(n, schema, last ? context.siblings : undefined),
    );
  });
  const seen = new Map<string, Suggestion>();
  const add = (s: Suggestion) => void (seen.has(s.label) || seen.set(s.label, s));
  if (context.valueFor === undefined) {
    for (const node of nodes) {
      for (const [name, property] of Object.entries(node.properties ?? {})) {
        if (context.siblings.has(name)) continue;
        add({
          label: name,
          kind: 'key',
          detail: node.required?.includes(name) ? 'required' : undefined,
          info: property.description,
        });
      }
    }
  } else {
    // A union's tag is completed from every member, so the sibling filter is not applied.
    for (const node of child(nodes, context.valueFor).flatMap((n) => expand(n, schema))) {
      const values = node.enum ?? (node.const !== undefined ? [node.const] : []);
      for (const v of values)
        add({ label: String(v), kind: 'value', info: node.description ?? node.title });
      if (node.items) {
        for (const item of expand(node.items, schema))
          for (const v of item.enum ?? []) add({ label: String(v), kind: 'value' });
      }
      if (node.type === 'boolean')
        ['true', 'false'].forEach((label) => add({ label, kind: 'value' }));
    }
  }
  return [...seen.values()];
}
