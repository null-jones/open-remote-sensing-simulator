import {
  keepPreviousData,
  useIsMutating,
  useMutation,
  useQuery,
  useQueryClient,
} from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';

import { api, ApiFailure, unwrap, type Kind, type Schema } from '../api/client';
import { describe, Dialog, Failure, Loading, projectHref, when } from '../components/ui';
import { CodeEditor, type EditorHandle, type Problem } from './CodeEditor';
import { RunChecks } from '../checks/RunChecks';
import { navigate } from '../lib/router';
import { hasComments } from './comments';
import { Conflict } from './Conflict';
import { useObjectInAddress, View3DButton } from '../scene3d/EditorLink';
import { drafts, useDraft, useOtherDrafts, type Draft, type OtherDraft } from './drafts';
import { History } from './History';
import type { SchemaNode } from './schema';

type Summary = Schema<'DocumentSummary'>;

function useDebounced<T>(value: T, ms: number): T {
  const [out, setOut] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setOut(value), ms);
    return () => clearTimeout(timer);
  }, [value, ms]);
  return out;
}

/** Revisions this tab saved, so that they are not announced as someone else's. */
const savedHere = new Set<string>();

export function DocumentEditor(props: {
  slug: string;
  project: string;
  kind: Kind;
  name: string;
  documents: Summary[];
  line?: number;
}) {
  const { slug, kind, name } = props;
  const path = { slug, kind, name };
  const where = { project: props.project, kind, name };
  const client = useQueryClient();

  const head = useQuery({
    queryKey: ['head', slug, kind, name],
    queryFn: async (): Promise<Schema<'RevisionInfo'> | null> => {
      try {
        const result = await unwrap(
          api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}/history', {
            params: { path, query: { limit: 1 } },
          }),
        );
        return result.revisions[0] ?? null;
      } catch (error) {
        if (error instanceof ApiFailure && error.info.code === 'document_not_found') return null;
        throw error;
      }
    },
    refetchInterval: 2_500,
  });
  const headId = head.data?.revision_id;

  const content = useQuery({
    queryKey: ['content', slug, kind, name, headId],
    enabled: !!headId,
    staleTime: Infinity,
    // The revision on screen stays until the next one has arrived.
    placeholderData: keepPreviousData,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}', {
          params: { path, query: { revision: headId } },
        }),
      ),
  });

  // Unsaved text lives in the draft store; without any, the editor shows the saved revision.
  const draft = useDraft(where);
  const others = useOtherDrafts(where);
  const [notice, setNotice] = useState<string>();
  const [showHistory, setShowHistory] = useState(false);
  const [reviewing, setReviewing] = useState(false);
  const [discarding, setDiscarding] = useState(false);
  const [warning, setWarning] = useState(false);
  const [showChecks, setShowChecks] = useState(true);
  const editor = useRef<EditorHandle>(null);

  const stored = content.data;
  const theirs = stored && stored.revision.revision_id === headId ? stored : undefined;
  const shown = draft?.text ?? stored?.text;
  useObjectInAddress(editor, shown);
  const dirty = !!draft;
  const saveKey = ['save', props.project, kind, name];
  // A save keeps going when its page is left, and its outcome is not somebody else's change.
  const saving = useIsMutating({ mutationKey: saveKey }) > 0;
  const behind = !saving && !!draft && !!theirs && theirs.revision.revision_id !== draft.base?.id;

  const baseOf = (document: typeof stored): Draft['base'] =>
    document
      ? {
          id: document.revision.revision_id,
          number: document.revision.number,
          text: document.text,
        }
      : null;

  const edit = (text: string) => {
    const now = drafts.own(where);
    if (now ? now.text === text : text === stored?.text) return;
    setNotice(undefined);
    const base = now ? now.base : baseOf(stored);
    if (base && text === base.text) drafts.remove(where);
    else drafts.write(where, { text, base });
  };

  // A draft that says what was saved meanwhile is not an unsaved change.
  useEffect(() => {
    if (!saving && theirs && drafts.own(where)?.text === theirs.text) drafts.remove(where);
  });

  const seen = useRef<number>(undefined);
  useEffect(() => {
    if (!theirs) return;
    const { number, author, revision_id } = theirs.revision;
    if (!draft && seen.current && number > seen.current && !savedHere.has(revision_id))
      setNotice(`Updated to revision ${number}, saved by ${author}.`);
    seen.current = number;
  }, [theirs, draft]);

  // Go to the line asked for in the address, once the text is there; then forget it, so that
  // asking for the same line again goes there again.
  const ready = shown !== undefined;
  useEffect(() => {
    if (!props.line || !ready || !editor.current) return;
    editor.current.goTo(props.line);
    navigate(projectHref(slug, 'documents', kind, name), { replace: true });
  }, [props.line, ready, slug, kind, name]);

  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [dirty]);

  const schema = {
    queryKey: ['schema', kind],
    staleTime: Infinity,
    queryFn: async () =>
      (await unwrap(
        api.GET('/api/v1/schemas/{kind}', { params: { path: { kind } } }),
      )) as SchemaNode,
  };
  // Fetched ahead, so that the first completion does not wait.
  useQuery(schema);
  const presets = useQuery({
    queryKey: ['presets'],
    queryFn: () => unwrap(api.GET('/api/v1/presets')),
  });

  // The service validates; the editor only shows where it pointed.
  const text = useDebounced(shown, 350);
  const check = useQuery({
    queryKey: ['check', slug, kind, name, headId, text],
    enabled: text !== undefined && head.data !== undefined,
    placeholderData: keepPreviousData,
    queryFn: () =>
      unwrap(
        api.PUT('/api/v1/projects/{slug}/documents/{kind}/{name}', {
          params: { path },
          body: {
            content: text!,
            base_revision: headId ?? null,
            dry_run: true,
            author: 'studio',
            message: '',
            text_format: 'yaml',
          },
        }),
      ),
  });
  // "No problems" may only be said of the text that is on screen.
  const checked = text === shown && !check.isFetching && !check.isPlaceholderData;
  const issues = check.data?.issues ?? [];
  const problems: Problem[] = issues.map((i) => ({
    line: i.line,
    severity: i.severity,
    // The line is already shown beside each problem.
    message:
      (i.path ? `${i.path.slice(1).replaceAll('/', ' › ')}: ` : '') +
      i.message.replace(/^line \d+, column \d+: /, ''),
  }));
  const errors = problems.filter((p) => p.severity === 'error').length;

  const save = useMutation({
    mutationKey: saveKey,
    mutationFn: async (submitted: Draft) => {
      const result = await unwrap(
        api.PUT('/api/v1/projects/{slug}/documents/{kind}/{name}', {
          params: { path },
          body: {
            content: submitted.text,
            base_revision: submitted.base?.id ?? null,
            author: 'studio',
            message: '',
            dry_run: false,
            text_format: 'yaml',
          },
        }),
      );
      const revision = result.revision!;
      savedHere.add(revision.revision_id);
      // The save has happened. Failing to read it back must not say otherwise.
      const back = await unwrap(
        api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}', {
          params: { path, query: { revision: revision.revision_id } },
        }),
      ).catch(() => undefined);
      const contentKey = ['content', slug, kind, name, revision.revision_id];
      const now = back ?? { ...(stored as NonNullable<typeof stored>), revision };
      if (!back) now.text = submitted.text;
      client.setQueryData(contentKey, now);
      if (!back) void client.invalidateQueries({ queryKey: contentKey });
      await client.cancelQueries({ queryKey: ['head', slug, kind, name] });
      client.setQueryData(['head', slug, kind, name], revision);
      // Text typed while the save was under way is kept as a new edit on the saved revision.
      const typed = drafts.own(where);
      if (typed && typed.text !== submitted.text)
        drafts.write(where, { text: typed.text, base: baseOf(now) });
      else drafts.remove(where);
      void client.invalidateQueries({ queryKey: ['documents', slug] });
      return { result, rewritten: now.text !== submitted.text };
    },
    onSuccess: ({ result, rewritten }, submitted) => {
      const number = result.revision!.number;
      const lost = hasComments(submitted.text);
      setNotice(
        result.created
          ? `Saved as revision ${number}.${
              lost ? ' Comments were removed.' : rewritten ? ' Stored in standard form.' : ''
            }`
          : lost
            ? 'No new revision: apart from comments, which are not kept, nothing had changed.'
            : 'Nothing changed, so no new revision was made.',
      );
    },
    onError: (error) => {
      setNotice(undefined);
      if (error instanceof ApiFailure && error.info.code === 'revision_conflict') {
        void head.refetch().then(() => setReviewing(true));
      }
    },
  });

  const onSave = () => {
    const now = drafts.own(where);
    if (!now || saving) return;
    if (behind) setReviewing(true);
    else if (hasComments(now.text)) setWarning(true);
    else save.mutate(now);
  };

  // Ctrl or Cmd + S saves wherever the focus is, not only inside the text.
  const saveRef = useRef(onSave);
  saveRef.current = onSave;
  useEffect(() => {
    const keys = (event: KeyboardEvent) => {
      if (event.defaultPrevented || !(event.metaKey || event.ctrlKey) || event.key !== 's') return;
      event.preventDefault();
      saveRef.current();
    };
    window.addEventListener('keydown', keys);
    return () => window.removeEventListener('keydown', keys);
  }, []);

  const refused =
    save.error instanceof ApiFailure && save.error.info.code === 'spec_validation'
      ? save.error
      : undefined;
  const conflicted =
    save.error instanceof ApiFailure && save.error.info.code === 'revision_conflict';
  const editedByHand =
    save.error instanceof ApiFailure && save.error.info.code === 'document_edited';

  const extra = (keys: string[], key: string, source: string): string[] => {
    const named = (k: Kind) =>
      props.documents.filter((d) => d.kind === k).map((d) => `${k}s/${d.name}.yaml`);
    const parent = keys[keys.length - 1];
    if (key === 'material') {
      const block = /^materials:\n((?:[ \t].*\n?|\n)*)/m.exec(source)?.[1] ?? '';
      return [...block.matchAll(/^ {2}([a-z][a-z0-9_-]*):/gm)].map((m) => m[1]!);
    }
    if (kind === 'run' && (parent === 'scene' || parent === 'sensor' || parent === 'atmosphere')) {
      if (key === 'path') return named(parent);
      if (key === 'preset')
        return (presets.data ?? []).filter((p) => p.kind === parent).map((p) => p.id);
    }
    return [];
  };

  const abandoned = others.filter(
    (o) => o.open === false && o.draft.text !== stored?.text && o.draft.text !== draft?.text,
  );
  const elsewhere = others.some((o) => o.open);
  const left = (o: OtherDraft) => (
    <div className="banner warn recovery" role="alert" key={o.owner}>
      <span>
        <b>A closed tab left unsaved edits</b> to this document
        {o.draft.base ? `, made from revision ${o.draft.base.number}` : ''},{' '}
        {when(new Date(o.draft.at).toISOString())}.
        {dirty && ' Save or discard what you have here to open them.'}
      </span>
      <button type="button" disabled={dirty} onClick={() => drafts.restore(where, o.owner)}>
        Open them
      </button>
      <button type="button" onClick={() => drafts.discard(where, o.owner)}>
        Throw them away
      </button>
    </div>
  );

  if (shown === undefined) {
    const error = head.error ?? content.error;
    if (error)
      return (
        <div className="page">
          <Failure error={error} retry={() => void head.refetch()} />
        </div>
      );
    if (head.data === null)
      return (
        <div className="page">
          {abandoned.map(left)}
          <div className="notice">
            {elsewhere
              ? `The ${kind} “${name}” is being written in another tab and is not saved yet.`
              : `There is no ${kind} called “${name}” in this project.`}
          </div>
        </div>
      );
    return (
      <div className="page">
        <Loading what={`${kind} ${name}`} />
      </div>
    );
  }

  const number = draft ? draft.base?.number : stored?.revision.number;
  const state = !number
    ? 'Not saved yet'
    : dirty
      ? `Unsaved changes to revision ${number}`
      : `Saved · revision ${number}`;

  return (
    <div className="editor">
      <div className="toolbar">
        <h1>
          <span className="muted">{kind} /</span> {name}
        </h1>
        <span className={dirty ? 'state dirty' : 'state'} role="status">
          {state}
          {head.data && !dirty && (
            <span className="muted">
              {' '}
              by {head.data.author}, {when(head.data.timestamp_utc)}
            </span>
          )}
        </span>
        <span className="spacer" />
        {dirty && (
          <button type="button" onClick={() => setDiscarding(true)}>
            Discard
          </button>
        )}
        <View3DButton slug={slug} kind={kind} name={name} editor={editor} text={shown} />
        {kind === 'run' && head.data && (
          <button type="button" aria-pressed={showChecks} onClick={() => setShowChecks((v) => !v)}>
            Run check
          </button>
        )}
        <button
          type="button"
          aria-pressed={showHistory}
          disabled={!head.data}
          onClick={() => setShowHistory((v) => !v)}
        >
          History
        </button>
        <button
          type="button"
          className="primary"
          disabled={!dirty || saving}
          onClick={onSave}
          title="Save (Ctrl or ⌘ + S)"
        >
          {saving ? 'Saving…' : 'Save'}
        </button>
      </div>

      {abandoned.map(left)}
      {elsewhere && (
        <div className="banner" role="status">
          <span>
            Another tab has unsaved edits to this document too. Each tab keeps its own; the second
            to save will be asked to combine them.
          </span>
        </div>
      )}
      {behind && theirs && (
        <div className="banner warn" role="alert">
          <span>
            <b>{theirs.revision.author}</b> saved revision {theirs.revision.number} while you were
            editing.
          </span>
          <button type="button" onClick={() => setReviewing(true)}>
            Review and combine
          </button>
        </div>
      )}
      {notice && (
        <div className="banner" role="status">
          <span>{notice}</span>
          <button
            type="button"
            className="ghost small"
            onClick={() => setNotice(undefined)}
            aria-label="Dismiss"
          >
            ✕
          </button>
        </div>
      )}
      {save.error && !conflicted && (
        <div className="banner error" role="alert">
          <span>
            {refused
              ? 'Not saved: fix the problems listed below first.'
              : editedByHand
                ? 'Not saved: the file was changed outside the Studio. Review that change above.'
                : `Not saved. ${describe(save.error)}`}
          </span>
        </div>
      )}

      <div className={kind === 'run' ? 'editor-body with-checks' : 'editor-body'}>
        <div className="editor-main">
          <CodeEditor
            handle={editor}
            label={`${kind} ${name}, YAML`}
            value={shown}
            onChange={edit}
            onSave={onSave}
            problems={problems}
            schema={() => client.ensureQueryData(schema)}
            extra={extra}
          />
          <section className="problems" aria-label="Problems">
            <h2>
              {check.error
                ? 'Not checked'
                : !check.data || (!checked && !errors)
                  ? 'Checking…'
                  : errors
                    ? `${errors} problem${errors > 1 ? 's' : ''}`
                    : problems.length
                      ? `${problems.length} warning${problems.length > 1 ? 's' : ''}`
                      : 'No problems'}
              <span className="muted">
                {' '}
                · Ctrl+Space completes · Esc, then Tab leaves the editor
              </span>
            </h2>
            {check.error && (
              <p className="muted">
                {check.error instanceof ApiFailure && check.error.info.code === 'document_edited'
                  ? 'The file was changed outside the Studio: review that change above first.'
                  : describe(check.error)}
              </p>
            )}
            <ul>
              {problems.map((p, i) => (
                <li key={i}>
                  <button type="button" onClick={() => editor.current?.goTo(p.line ?? 1)}>
                    <span className={p.severity === 'error' ? 'bad' : 'caution'}>
                      {p.severity === 'error' ? '✕' : '!'}
                    </span>
                    <span className="mono muted">{p.line ? `line ${p.line}` : 'document'}</span>
                    <span>{p.message}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        </div>
        {kind === 'run' && showChecks && !showHistory && head.data && (
          <RunChecks
            key={name}
            slug={slug}
            name={name}
            stamp={props.documents.map((d) => d.current?.revision_id).join()}
            dirty={dirty}
          />
        )}
        {showHistory && head.data && (
          <History
            {...path}
            head={head.data}
            dirty={dirty}
            onRestored={(revision) => {
              savedHere.add(revision.revision_id);
              setNotice(`Restored as revision ${revision.number}.`);
              void head.refetch();
              void client.invalidateQueries({ queryKey: ['documents', slug] });
            }}
          />
        )}
      </div>

      {reviewing && draft && theirs && behind && (
        <Conflict
          mine={draft.text}
          base={draft.base?.text ?? ''}
          theirs={theirs.text}
          revision={theirs.revision}
          onClose={() => setReviewing(false)}
          onUse={(merged) => {
            if (merged === theirs.text) drafts.remove(where);
            else drafts.write(where, { text: merged, base: baseOf(theirs) });
            setReviewing(false);
            save.reset();
            setNotice(
              merged === theirs.text
                ? `Now showing revision ${theirs.revision.number}.`
                : 'Check the result, then save it.',
            );
          }}
        />
      )}
      {warning && draft && (
        <Dialog title="Saving removes the comments" onClose={() => setWarning(false)}>
          <p>
            This text has comments (lines or endings that start with <code>#</code>). Documents are
            stored in a standard form, so the comments will be removed and cannot be brought back.
          </p>
          <footer>
            <button type="button" onClick={() => setWarning(false)} data-autofocus>
              Keep editing
            </button>
            <button
              type="button"
              className="primary"
              onClick={() => {
                setWarning(false);
                const now = drafts.own(where);
                if (now) save.mutate(now);
              }}
            >
              Save without comments
            </button>
          </footer>
        </Dialog>
      )}
      {discarding && draft && (
        <Dialog title="Discard unsaved changes?" onClose={() => setDiscarding(false)}>
          <p>
            {draft.base
              ? `The editor will return to the saved revision. Your edits to “${name}” are lost.`
              : `“${name}” was never saved, so it disappears.`}
          </p>
          <footer>
            <button type="button" onClick={() => setDiscarding(false)} data-autofocus>
              Keep editing
            </button>
            <button
              type="button"
              className="danger"
              onClick={() => {
                setDiscarding(false);
                save.reset();
                const unsaved = !draft.base;
                drafts.remove(where);
                if (unsaved) window.history.back();
              }}
            >
              Discard
            </button>
          </footer>
        </Dialog>
      )}
    </div>
  );
}
