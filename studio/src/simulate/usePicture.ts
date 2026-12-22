import { useEffect, useRef, useState, useSyncExternalStore } from 'react';

import { api, failure, send, unwrap } from '../api/client';
import { Follower, type Picture } from './follow';

/** Pictures of runs looked at in this visit, so that a stopped run's last picture, which the
 * server does not keep, is still there after a look elsewhere. */
const KEPT = 4;
const kept = new Map<string, Picture<ImageBitmap>>();

function keep(job: string, picture: Picture<ImageBitmap>) {
  kept.delete(job);
  kept.set(job, picture);
  for (const old of kept.keys()) {
    if (kept.size <= KEPT) break;
    kept.delete(old);
  }
}

const watch = (changed: () => void) => {
  document.addEventListener('visibilitychange', changed);
  return () => document.removeEventListener('visibilitychange', changed);
};

/** True while the page can be seen. */
export const useVisible = () =>
  useSyncExternalStore(watch, () => document.visibilityState !== 'hidden');

/**
 * The picture of `job`. `change` is anything that differs when the job has moved on (its change
 * counter and state): only then is the server asked, and only while the page can be seen. `beat` is
 * when the job was last asked about (the page's one poll loop): a question that failed is asked
 * again then.
 */
export function usePicture(slug: string, job: string | undefined, change: string, beat: number) {
  const visible = useVisible();
  const [picture, setPicture] = useState<Picture<ImageBitmap>>({});
  const [shownJob, setShownJob] = useState(job);
  if (shownJob !== job) {
    setShownJob(job);
    setPicture((job && kept.get(job)) || {});
  }
  const follower = useRef<Follower<ImageBitmap>>(null);
  useEffect(() => {
    if (!job) return;
    const params = { path: { slug, job_id: job } };
    const made = new Follower<ImageBitmap>(
      {
        status: () => unwrap(api.GET('/api/v1/projects/{slug}/jobs/{job_id}/preview', { params })),
        image: async () => {
          const url = `/api/v1/projects/${encodeURIComponent(slug)}/jobs/${encodeURIComponent(job)}/preview.png`;
          const response = await send(url);
          if (!response.ok) throw await failure(response);
          return createImageBitmap(await response.blob());
        },
      },
      kept.get(job) ?? {},
      (next) => {
        keep(job, next);
        setPicture(next);
      },
    );
    follower.current = made;
    return () => {
      made.stop();
      follower.current = null;
    };
  }, [slug, job]);
  useEffect(() => {
    if (visible) follower.current?.poke();
  }, [slug, job, change, visible]);
  useEffect(() => {
    if (visible) follower.current?.beat();
  }, [beat, visible]);
  return picture;
}
