// The theme's two icon buttons on a narrow screen have no accessible name; give them one.
const names = { drawer: 'Open navigation', 'search-toggle': 'Search' };
const label = () => {
  for (const [component, name] of Object.entries(names)) {
    for (const button of document.querySelectorAll(`button[data-md-component="${component}"]`)) {
      if (!button.hasAttribute('aria-label')) button.setAttribute('aria-label', name);
    }
  }
};
new MutationObserver(label).observe(document.documentElement, { childList: true, subtree: true });
label();
