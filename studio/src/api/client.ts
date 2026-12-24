import createClient from 'openapi-fetch';

import type { components, paths } from './schema';

export type Schema<K extends keyof components['schemas']> = components['schemas'][K];
export type ErrorInfo = Schema<'ServiceErrorInfo'>;
export type Kind = Schema<'DocumentKind'>;
export const KINDS: readonly Kind[] = ['scene', 'sensor', 'atmosphere', 'run', 'dataset'];

export class ApiFailure extends Error {
  constructor(
    readonly status: number,
    readonly info: ErrorInfo,
  ) {
    super(info.message);
    this.name = 'ApiFailure';
  }
}

/** The server could not be reached at all (stopped, network, proxy without a backend). */
export class Unreachable extends Error {
  constructor() {
    super('The ORSS server cannot be reached.');
    this.name = 'Unreachable';
  }
}

type Listener = (reachable: boolean) => void;
const listeners = new Set<Listener>();
let reachable = true;

export const connection = {
  get reachable() {
    return reachable;
  },
  subscribe(listener: Listener) {
    listeners.add(listener);
    return () => void listeners.delete(listener);
  },
  report(value: boolean) {
    if (value === reachable) return;
    reachable = value;
    listeners.forEach((l) => l(value));
  },
};

/** Waits before asking again of a server that says it is busy (503 "busy"): 8 s in all. */
const BUSY_WAITS_MS = [250, 500, 1000, 2000, 4000];

const pause = (ms: number, signal: AbortSignal | null | undefined) =>
  new Promise<void>((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason as Error);
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      'abort',
      () => {
        clearTimeout(timer);
        reject(signal.reason as Error);
      },
      { once: true },
    );
  });

export async function send(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const signal = init?.signal ?? (input instanceof Request ? input.signal : undefined);
  for (let attempt = 0; ; attempt += 1) {
    // A request's body can be read once, so each attempt sends a copy.
    const response = await once(input instanceof Request ? input.clone() : input, init);
    const wait = BUSY_WAITS_MS[attempt];
    if (response.status !== 503 || wait === undefined) return response;
    const body = (await response
      .clone()
      .json()
      .catch(() => undefined)) as ErrorInfo | undefined;
    // Only "busy" promises that nothing was done.
    if (body?.code !== 'busy') return response;
    await pause(wait, signal);
  }
}

async function once(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(input, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
    connection.report(false);
    throw new Unreachable();
  }
  // A development proxy answers 502 with no body when the server is down.
  if (response.status === 502) {
    connection.report(false);
    throw new Unreachable();
  }
  connection.report(true);
  return response;
}

export const api = createClient<paths>({
  baseUrl: typeof window === 'undefined' ? 'http://localhost' : window.location.origin,
  fetch: (request) => send(request),
});

export async function failure(response: Response, body?: unknown): Promise<ApiFailure> {
  const info =
    (body as ErrorInfo | undefined) ??
    ((await response.json().catch(() => undefined)) as ErrorInfo | undefined);
  return new ApiFailure(
    response.status,
    info?.code
      ? info
      : {
          code: 'http_error',
          message: `The server answered ${response.status}.`,
          error_type: 'HTTPException',
          details: {},
          field_errors: [],
          issues: [],
          valid: [],
        },
  );
}

/** The data of a call, or a thrown ApiFailure. */
export async function unwrap<T>(
  call: Promise<{ data?: T; error?: unknown; response: Response }>,
): Promise<T> {
  const { data, error, response } = await call;
  if (!response.ok) throw await failure(response, error);
  return data as T;
}
