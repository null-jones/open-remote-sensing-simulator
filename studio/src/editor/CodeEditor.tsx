import {
  autocompletion,
  closeBrackets,
  closeBracketsKeymap,
  completionKeymap,
  type CompletionContext,
  type CompletionResult,
} from '@codemirror/autocomplete';
import { defaultKeymap, history, historyKeymap, indentWithTab } from '@codemirror/commands';
import { yaml } from '@codemirror/lang-yaml';
import {
  bracketMatching,
  HighlightStyle,
  indentOnInput,
  indentUnit,
  syntaxHighlighting,
} from '@codemirror/language';
import { lintGutter, lintKeymap, setDiagnostics, type Diagnostic } from '@codemirror/lint';
import { highlightSelectionMatches, searchKeymap } from '@codemirror/search';
import { EditorState } from '@codemirror/state';
import {
  drawSelection,
  EditorView,
  highlightActiveLine,
  highlightActiveLineGutter,
  keymap,
  lineNumbers,
  type KeyBinding,
} from '@codemirror/view';
import { tags } from '@lezer/highlight';
import { useEffect, useImperativeHandle, useRef, type Ref } from 'react';

import { contextAt, suggest, type SchemaNode, type Suggestion } from './schema';

export interface Problem {
  line: number | null;
  message: string;
  severity: 'error' | 'warning';
}

export interface EditorHandle {
  goTo(line: number): void;
  /** The line the cursor is on, counted from 1. */
  cursorLine(): number;
}

const highlight = HighlightStyle.define([
  { tag: [tags.propertyName, tags.definition(tags.propertyName)], color: 'var(--syn-key)' },
  { tag: tags.string, color: 'var(--syn-string)' },
  { tag: [tags.number, tags.bool, tags.null], color: 'var(--syn-number)' },
  { tag: tags.comment, color: 'var(--muted)', fontStyle: 'italic' },
  { tag: tags.punctuation, color: 'var(--muted)' },
]);

export function CodeEditor(props: {
  value: string;
  onChange: (value: string) => void;
  onSave: () => void;
  problems: Problem[];
  /** Asked at completion time, so a request made before the schema arrives still answers. */
  schema: () => Promise<SchemaNode>;
  /** Values that depend on the project: material ids, document paths, presets. */
  extra: (path: string[], key: string, text: string) => string[];
  label: string;
  handle?: Ref<EditorHandle>;
}) {
  const host = useRef<HTMLDivElement>(null);
  const view = useRef<EditorView>(null);
  // True while the value from outside is being written in: that is not the person typing.
  const following = useRef(false);
  const latest = useRef(props);
  latest.current = props;

  useEffect(() => {
    const complete = async (ctx: CompletionContext): Promise<CompletionResult | null> => {
      const text = ctx.state.doc.toString();
      const where = contextAt(text, ctx.pos);
      if (!where || (!ctx.explicit && !where.word)) return null;
      const schema = await latest.current.schema().catch(() => undefined);
      if (!schema || ctx.aborted) return null;
      const { extra } = latest.current;
      const found: Suggestion[] = suggest(schema, where);
      if (where.valueFor !== undefined) {
        for (const label of extra(where.path, where.valueFor, text))
          if (!found.some((f) => f.label === label)) found.push({ label, kind: 'value' });
      }
      return {
        from: ctx.pos - where.word.length,
        options: found.map((s) => ({
          label: s.label,
          type: s.kind === 'key' ? 'property' : 'enum',
          detail: s.detail,
          info: s.info,
          apply: s.kind === 'key' ? `${s.label}: ` : s.label,
          boost: s.detail === 'required' ? 1 : 0,
        })),
      };
    };
    const save: KeyBinding = {
      key: 'Mod-s',
      preventDefault: true,
      run: () => {
        latest.current.onSave();
        return true;
      },
    };
    const editor = new EditorView({
      parent: host.current!,
      state: EditorState.create({
        doc: latest.current.value,
        extensions: [
          lineNumbers(),
          highlightActiveLineGutter(),
          highlightActiveLine(),
          drawSelection(),
          history(),
          indentUnit.of('  '),
          indentOnInput(),
          bracketMatching(),
          closeBrackets(),
          highlightSelectionMatches(),
          lintGutter(),
          yaml(),
          syntaxHighlighting(highlight),
          autocompletion({ override: [complete] }),
          keymap.of([
            save,
            ...closeBracketsKeymap,
            ...completionKeymap,
            ...lintKeymap,
            ...searchKeymap,
            ...historyKeymap,
            ...defaultKeymap,
            indentWithTab,
          ]),
          EditorView.contentAttributes.of({
            'aria-label': latest.current.label,
            // Tab indents here: whoever cannot see the note on keys is told the way out.
            'aria-description': 'Press Escape, then Tab, to leave the editor.',
          }),
          EditorView.updateListener.of((update) => {
            if (update.docChanged && !following.current)
              latest.current.onChange(update.state.doc.toString());
          }),
        ],
      }),
    });
    view.current = editor;
    return () => editor.destroy();
  }, []);

  useEffect(() => {
    const editor = view.current!;
    const current = editor.state.doc.toString();
    if (current === props.value) return;
    // Replace only what differs, so the cursor stays where it was when possible.
    let start = 0;
    while (start < current.length && current[start] === props.value[start]) start += 1;
    let end = 0;
    while (
      end < current.length - start &&
      end < props.value.length - start &&
      current[current.length - 1 - end] === props.value[props.value.length - 1 - end]
    )
      end += 1;
    following.current = true;
    editor.dispatch({
      changes: {
        from: start,
        to: current.length - end,
        insert: props.value.slice(start, props.value.length - end),
      },
    });
    following.current = false;
  }, [props.value]);

  useEffect(() => {
    const editor = view.current!;
    const { doc } = editor.state;
    const diagnostics: Diagnostic[] = props.problems.map((p) => {
      const line = doc.line(Math.min(Math.max(p.line ?? 1, 1), doc.lines));
      return {
        from: line.from + (line.text.length - line.text.trimStart().length),
        to: line.to,
        severity: p.severity,
        message: p.message,
      };
    });
    editor.dispatch(setDiagnostics(editor.state, diagnostics));
  }, [props.problems, props.value]);

  useImperativeHandle(props.handle, () => ({
    goTo(line: number) {
      const editor = view.current!;
      const target = editor.state.doc.line(Math.min(Math.max(line, 1), editor.state.doc.lines));
      editor.dispatch({ selection: { anchor: target.from }, scrollIntoView: true });
      editor.focus();
    },
    cursorLine() {
      const state = view.current!.state;
      return state.doc.lineAt(state.selection.main.head).number;
    },
  }));

  return <div className="code" ref={host} />;
}
