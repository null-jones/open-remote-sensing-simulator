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
  /** Whether the run is a quick one, as the live picture said. */
  quick?: boolean;
  /** The server took the live picture of a running job away: it showed nothing current. */
  lost?: boolean;
  /** The last question was not answered. */
  broken?: boolean;
}

export interface Source<T> {
  status(): Promise<Status>;
  image(): Promise<T>;
}

export class Follower<T> {
  private busy = false;
  private again = false;
  private stopped = false;
  private failed = false;

  constructor(
    private source: Source<T>,
    private shown: Picture<T>,
    private tell: (picture: Picture<T>) => void,
  ) {}

  /** Something may have changed. */
  poke = () => {
    if (this.stopped) return;
    if (this.busy) {
      this.again = true;
      return;
    }
    void this.look();
  };

  /** The page's poll loop has asked about the job again: try once more what did not work. */
  beat = () => {
    if (this.failed) this.poke();
  };

  stop() {
    this.stopped = true;
  }

  private async look() {
    this.busy = true;
    this.failed = false;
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
        const quick = status.live?.quick ?? this.shown.quick;
        let next: Picture<T> = { ...this.shown, status, quick, broken: false };
        if (key !== undefined && key !== this.shown.key) {
          const image = await this.source.image();
          if (this.stopped) return;
          next = { status, image, key, quick };
        } else if (key === undefined && status.job_state === 'running' && this.shown.key) {
          // A picture that will not move again would pass for the run's own.
          next = { status, quick, lost: true };
        }
        this.shown = next;
        this.tell(next);
      } while (this.again);
    } catch {
      // Unreachable, or the picture went between the two questions: asked again at the next beat.
      this.failed = true;
      if (!this.stopped) this.tell({ ...this.shown, broken: true });
    } finally {
      this.busy = false;
    }
  }
}
