/** A map file sent to the server in pieces; the server says how large a piece is, and refuses. */
import { api, unwrap, type Schema } from '../api/client';

/** The bytes of a part of a file, base64. */
function base64(part: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const url = reader.result as string;
      resolve(url.slice(url.indexOf(',') + 1));
    };
    reader.onerror = () => reject(new Error('The file cannot be read any more.'));
    reader.readAsDataURL(part);
  });
}

export async function sendMap(
  slug: string,
  file: File,
  signal: AbortSignal,
  onProgress: (part: number) => void,
): Promise<Schema<'KeptMap'>> {
  const begun = await unwrap(
    api.POST('/api/v1/projects/{slug}/maps/uploads', {
      params: { path: { slug } },
      body: { size_bytes: file.size },
    }),
  );
  const path = { slug, upload_id: begun.upload_id };
  const drop = () =>
    void api
      .DELETE('/api/v1/projects/{slug}/maps/uploads/{upload_id}', {
        params: { path },
        keepalive: true,
      })
      .catch(() => undefined);
  window.addEventListener('pagehide', drop);
  try {
    signal.throwIfAborted();
    const piece = begun.piece_bytes;
    for (let index = 0; index * piece < file.size; index += 1) {
      const data = await base64(file.slice(index * piece, (index + 1) * piece));
      await unwrap(
        api.PUT('/api/v1/projects/{slug}/maps/uploads/{upload_id}/pieces/{index}', {
          params: { path: { ...path, index } },
          body: { data },
          signal,
        }),
      );
      onProgress(Math.min(1, ((index + 1) * piece) / file.size));
    }
    return await unwrap(
      api.POST('/api/v1/projects/{slug}/maps/uploads/{upload_id}/finish', {
        params: { path },
        signal,
      }),
    );
  } catch (error) {
    drop();
    throw error;
  } finally {
    window.removeEventListener('pagehide', drop);
  }
}
