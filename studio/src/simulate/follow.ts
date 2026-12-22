/**
 * Follows the picture of one job: asks what it looks like when told that something changed, and
 * fetches the PNG only when the server has another one. One request at a time; a change that
 * arrives meanwhile is asked about once, afterwards.
 */
import type { Schema } from '../api/client';

type Status = Schema<'PreviewStatus'>;

export interface Picture<T> {
  status?: Status;
  /** The last picture there was; kept when the server has none any more. */
  image?: T;
  /** `final`, or the number of the live picture. */
  key?: string;
}

export interface Source<T> {
  status(): Promise<Status>;
  image(): Promise<T>;
}

export class Follower<T> {
  private busy = false;
  private again = false;
  private stopped = false;
  private retry: ReturnType<typeof setTimeout> | undefined;

  constructor(
    private source: Source<T>,
    private shown: Picture<T>,
    private tell: (picture: Picture<T>) => void,
    private retryMs = 2000,
  ) {}

  /** Something may have changed. */
  poke = () => {
    if (this.stopped) return;
    clearTimeout(this.retry);
    if (this.busy) {
      this.again = true;
      return;
    }
    void this.look();
  };

  stop() {
    this.stopped = true;
    clearTimeout(this.retry);
  }

  private async look() {
    this.busy = true;
    try {
      do {
        this.again = false;
        const status = await this.source.status();
        if (this.stopped) return;
        const key =
          status.picture === 'final'
            ? 'final'
            : status.picture === 'live' && status.live
              ? String(status.live.version)
              : undefined;
        let next: Picture<T> = { ...this.shown, status };
        if (key !== undefined && key !== this.shown.key) {
          const image = await this.source.image();
          if (this.stopped) return;
          next = { status, image, key };
        }
        this.shown = next;
        this.tell(next);
      } while (this.again);
    } catch {
      // Unreachable, or the picture went between the two questions: ask again in a moment.
      if (!this.stopped) this.retry = setTimeout(this.poke, this.retryMs);
    } finally {
      this.busy = false;
    }
  }
}
