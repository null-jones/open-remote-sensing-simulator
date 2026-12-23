/** Who is to be credited for the picture: the authors of its models and its map data. */
import { Info } from '../ui';
import type { Credit } from './record';

/** The address as a link if it is a web address. It comes from a file beside a model. */
function Web({ url, children }: { url: string | undefined; children: string }) {
  if (!url || !/^https?:\/\//i.test(url)) return <>{children}</>;
  return (
    <a href={url} target="_blank" rel="noreferrer">
      {children}
    </a>
  );
}

export function Credits({ credits }: { credits: readonly Credit[] }) {
  if (!credits.length) return null;
  return (
    <Info title="Credits">
      <ul className="look-credits">
        {credits.map((c, i) => (
          <li key={i}>
            <b>
              <Web url={c.source}>{c.title}</Web>
            </b>
            {c.author && ` by ${c.author}`}
            {' · '}
            <Web url={c.licenceUrl}>{c.licence || 'licence not stated'}</Web>
          </li>
        ))}
      </ul>
    </Info>
  );
}
