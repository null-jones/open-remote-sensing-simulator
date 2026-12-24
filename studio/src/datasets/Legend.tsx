/** What the colours of the boxes mean; the server draws them (dataset_view.py). */
export function Legend(props: { grouped?: boolean }) {
  return (
    <ul className="datasets-legend" aria-label="Box colours">
      <li data-box="whole">Whole</li>
      <li data-box="cut">Cut by the edge</li>
      {props.grouped && <li data-box="grouped">Group</li>}
    </ul>
  );
}
