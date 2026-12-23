import { Info } from '../ui';

/** Said where the example's car park stands in box cars for want of an asset library. */
export function SimpleShapesNotice() {
  return (
    <div className="notice row" role="note" aria-label="Vehicle models">
      <span>Cars here are simple shapes.</span>
      <span className="ui">
        <Info title="Vehicle models">
          <p>
            Real cars and trees come from the ORSS asset library, which is not set, or cannot be
            read. Start the server with <code>ORSS_ASSET_LIBRARY</code> (its <code>assets</code>{' '}
            folder) and make the example again.
          </p>
        </Info>
      </span>
    </div>
  );
}
