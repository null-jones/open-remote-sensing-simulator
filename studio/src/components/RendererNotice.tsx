import { useState } from 'react';

import type { Renderer } from '../lib/info';
import { Button, Info } from '../ui';

/** Said wherever Simulate is off because the server cannot render. */
export function RendererNotice({ renderer }: { renderer: Renderer }) {
  const broken = renderer.code === 'renderer_broken';
  return (
    <div className="notice row" role="note" aria-label="Renderer">
      <span>{broken ? 'The renderer cannot be loaded.' : 'No renderer is installed.'}</span>
      <span className="ui">
        <Info title="Renderer">
          <p>
            {broken ? (
              <>
                Run this in the source checkout, then restart <code>orss serve</code>.{' '}
                <code>orss doctor</code> says why it fails.
              </>
            ) : (
              'Run this in the source checkout. The Studio notices it when you come back.'
            )}
          </p>
          {renderer.command && <Command command={renderer.command} />}
        </Info>
      </span>
    </div>
  );
}

function Command({ command }: { command: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <>
      <p className="command">
        <code>{command}</code>
      </p>
      {/* Where the browser gives no clipboard the command is still there to select. */}
      <Button
        onClick={() =>
          void navigator.clipboard?.writeText(command).then(
            () => setCopied(true),
            () => setCopied(false),
          )
        }
      >
        {copied ? 'Copied' : 'Copy command'}
      </Button>
    </>
  );
}
