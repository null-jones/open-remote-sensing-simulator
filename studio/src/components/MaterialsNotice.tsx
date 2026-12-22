/** Said before a run that takes spectra from a material pack when none is set up. */
export function MaterialsNotice() {
  return (
    <div className="notice" role="note" aria-label="Material spectra">
      No material spectra are set up, so this run cannot be simulated.
      <details>
        <summary>What to set</summary>
        <p>
          Start the server with <code>ORSS_MATERIAL_PACK</code> (a saved pack) or{' '}
          <code>ORSS_OPENSPECLIB_DIR</code> (an OpenSpecLib release).
        </p>
      </details>
    </div>
  );
}
