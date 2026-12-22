// What the document editor needs of the 3D view: a button to it, and the way back.
import { useEffect, useRef, type RefObject } from 'react';

import type { Kind } from '../api/client';
import { projectHref } from '../components/ui';
import type { EditorHandle } from '../editor/CodeEditor';
import { navigate } from '../lib/router';
import { entryAt, lineOf } from './links';

export function View3DButton(props: {
  slug: string;
  kind: Kind;
  name: string;
  editor: RefObject<EditorHandle | null>;
  text: string;
}) {
  if (props.kind !== 'scene' && props.kind !== 'run') return null;
  const open = () => {
    // The object the cursor is in is selected in the view (a run's text names none).
    const line = props.editor.current?.cursorLine();
    const id = props.kind === 'scene' && line ? entryAt(props.text, line) : undefined;
    const query = id ? `?select=${encodeURIComponent(id)}` : '';
    navigate(projectHref(props.slug, 'view3d', props.kind, props.name) + query);
  };
  return (
    <button type="button" onClick={open} title="See the saved document in 3D">
      3D view
    </button>
  );
}

/** Go to the object named by `?object=` once the text is there. */
export function useObjectInAddress(
  editor: RefObject<EditorHandle | null>,
  text: string | undefined,
) {
  const done = useRef(false);
  useEffect(() => {
    if (done.current || text === undefined || !editor.current) return;
    done.current = true;
    const id = new URLSearchParams(window.location.search).get('object');
    const line = id ? lineOf(text, id) : undefined;
    if (line) editor.current.goTo(line);
  });
}
