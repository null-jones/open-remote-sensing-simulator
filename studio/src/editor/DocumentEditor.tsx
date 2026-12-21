import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback, useEffect, useRef, useState } from 'react';

import { api, ApiFailure, unwrap, type Kind, type Schema } from '../api/client';
import { describe, Dialog, Failure, Loading, when } from '../components/ui';
import { CodeEditor, type EditorHandle, type Problem } from './CodeEditor';
import { Conflict } from './Conflict';
import { drafts, type Draft } from './drafts';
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

export function DocumentEditor(props: {
  slug: string;
  kind: Kind;
  name: string;
  documents: Summary[];
}) {
  const { slug, kind, name } = props;
  const path = { slug, kind, name };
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
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}', {
          params: { path, query: { revision: headId } },
        }),
      ),
  });

  const [draft, setDraft] = useState<Draft | null>(() => drafts.read(slug, kind, name));
  const [notice, setNotice] = useState<string>();
  const [showHistory, setShowHistory] = useState(false);
  const [reviewing, setReviewing] = useState(false);
  const [discarding, setDiscarding] = useState(false);
  const editor = useRef<EditorHandle>(null);

  const theirs =
    content.data && content.data.revision.revision_id === headId ? content.data : undefined;
  const dirty = !!draft && (!draft.base || draft.text !== draft.base.text);
  const behind = !!draft && !!theirs && theirs.revision.revision_id !== draft.base?.id;

  const adopt = useCallback((revision: Schema<'RevisionInfo'>, text: string) => {
    setDraft({ text, base: { id: revision.revision_id, number: revision.number, text } });
  }, []);

  // First load, and following other writers while there is nothing of ours to lose.
  useEffect(() => {
    if (!theirs) return;
    if (!draft) adopt(theirs.revision, theirs.text);
    else if (behind && !dirty) {
      // A save of ours can be one step ahead of the polled head: never go backwards.
      if (draft.base && theirs.revision.number < draft.base.number) return;
      adopt(theirs.revision, theirs.text);
      setNotice(
        `Updated to revision ${theirs.revision.number}, saved by ${theirs.revision.author}.`,
      );
    } else if (behind && draft.text === theirs.text) adopt(theirs.revision, theirs.text);
  }, [theirs, draft, dirty, behind, adopt]);

  // Keep unsaved text across reloads and server outages.
  useEffect(() => {
    if (!draft) return;
    if (dirty) drafts.write(slug, kind, name, draft);
    else drafts.remove(slug, kind, name);
  }, [draft, dirty, slug, kind, name]);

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
  const text = useDebounced(draft?.text, 350);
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
      const stored = await unwrap(
        api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}', {
          params: { path, query: { revision: result.revision!.revision_id } },
        }),
      );
      return { result, stored, submitted };
    },
    onSuccess: ({ result, stored, submitted }) => {
      const base = {
        id: stored.revision.revision_id,
        number: stored.revision.number,
        text: stored.text,
      };
      // Text typed while the save was under way is kept as a new edit.
      setDraft((now) => ({
        text: !now || now.text === submitted.text ? stored.text : now.text,
        base,
      }));
      client.setQueryData(['content', slug, kind, name, base.id], stored);
      client.setQueryData(['head', slug, kind, name], stored.revision);
      void client.invalidateQueries({ queryKey: ['documents', slug] });
      const rewritten = stored.text !== submitted.text;
      setNotice(
        result.created
          ? `Saved as revision ${base.number}.${
              rewritten ? ' Stored in standard form: comments are not kept.' : ''
            }`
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
    if (!draft || save.isPending) return;
    if (behind && dirty) setReviewing(true);
    else save.mutate(draft);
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

  if (!draft) {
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
          <div className="notice">
            There is no {kind} called <code>{name}</code> in this project.
          </div>
        </div>
      );
    return (
      <div className="page">
        <Loading what={`${kind} ${name}`} />
      </div>
    );
  }

  const state = !draft.base
    ? 'Not saved yet'
    : dirty
      ? `Unsaved changes to revision ${draft.base.number}`
      : `Saved · revision ${draft.base.number}`;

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
          disabled={!dirty || save.isPending}
          onClick={onSave}
          title="Save (Ctrl or ⌘ + S)"
        >
          {save.isPending ? 'Saving…' : 'Save'}
        </button>
      </div>

      {behind && dirty && theirs && (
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
              : `Not saved. ${describe(save.error)}`}
          </span>
        </div>
      )}

      <div className="editor-body">
        <div className="editor-main">
          <CodeEditor
            handle={editor}
            label={`${kind} ${name}, YAML`}
            value={draft.text}
            onChange={(value) => {
              setNotice(undefined);
              setDraft((d) => (d && d.text !== value ? { ...d, text: value } : d));
            }}
            onSave={onSave}
            problems={problems}
            schema={() => client.ensureQueryData(schema)}
            extra={extra}
          />
          <section className="problems" aria-label="Problems">
            <h2>
              {check.error
                ? 'Not checked'
                : !check.data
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
            {check.error && <p className="muted">{describe(check.error)}</p>}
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
        {showHistory && head.data && (
          <History
            {...path}
            head={head.data}
            dirty={dirty}
            onRestored={(revision) => {
              setNotice(`Restored as revision ${revision.number}.`);
              setDraft(null);
              void head.refetch();
              void client.invalidateQueries({ queryKey: ['documents', slug] });
            }}
          />
        )}
      </div>

      {reviewing && theirs && behind && (
        <Conflict
          mine={draft.text}
          base={draft.base?.text ?? ''}
          theirs={theirs.text}
          revision={theirs.revision}
          onClose={() => setReviewing(false)}
          onUse={(merged) => {
            setDraft({
              text: merged,
              base: {
                id: theirs.revision.revision_id,
                number: theirs.revision.number,
                text: theirs.text,
              },
            });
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
      {discarding && (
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
                if (theirs) adopt(theirs.revision, theirs.text);
                else {
                  drafts.remove(slug, kind, name);
                  window.history.back();
                }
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
