/** A click the browser should handle itself: a new tab or window, or another button. */
export const opensElsewhere = (event: {
  metaKey: boolean;
  ctrlKey: boolean;
  shiftKey: boolean;
  button: number;
}) => event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0;
