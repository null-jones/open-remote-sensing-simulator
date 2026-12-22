/** Whether the new page has put the focus somewhere itself, which is then left alone. */
export function focusTaken(
  held: Element | null,
  body: Element | null,
  /** Where a focus counts as the new page's: anywhere, when the stage stayed. */
  scope: string,
): boolean {
  return !!held && held !== body && held.getClientRects().length > 0 && !!held.closest(scope);
}
