/** "A place" among the scene cards: the way to the page that makes one from a map file. */
import type { DragEvent } from 'react';

import { Link, projectHref } from '../components/ui';
import { navigate } from '../lib/router';
import './place.css';

/** A file dropped on the card, for the page to take when it opens. */
let dropped: File | undefined;

export function takeDropped(): File | undefined {
  const file = dropped;
  dropped = undefined;
  return file;
}

/** Roads, houses and a pond, drawn: not a map of anywhere. */
function Sketch() {
  return (
    <svg className="place-sketch" viewBox="0 0 64 48" aria-hidden="true">
      <path d="M0 30H64M22 0V48" />
      <path d="M6 8h10v10H6zM28 10h8v12h-8zM44 8h12v8H44zM30 36h14v7H30z" />
      <circle cx="54" cy="39" r="5" />
    </svg>
  );
}

export function PlaceCard({ slug }: { slug: string }) {
  const href = projectHref(slug, 'place');
  return (
    <div
      className="place-card"
      onDragOver={(e: DragEvent) => e.preventDefault()}
      onDrop={(e: DragEvent) => {
        e.preventDefault();
        dropped = e.dataTransfer.files[0];
        navigate(href);
      }}
    >
      <Link to={href} className="setup-card">
        <Sketch />
        <span>A place</span>
      </Link>
    </div>
  );
}
