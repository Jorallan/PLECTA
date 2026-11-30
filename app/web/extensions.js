/** What another app may add to this page without copying it.
 *
 * The server tells the page which modules to load (`web_extensions` in
 * /api/catalog, only present when a server has registered any); `load` imports
 * each and calls its `install(info)` after the catalog is in `state` and
 * before the controls are built, so a module can put its own sections, panes
 * and toggles into the page and register what it draws and picks. With no
 * extension registered nothing here runs and the page is exactly what it was.
 *
 * A module hangs its behaviour on these seams, each a plain list of functions
 * the page calls in order:
 *
 *   hooks.annotate       (result)         after the page has annotated a result
 *                                         (add to `result._extent`, index things)
 *   hooks.result         (result)         after a reconstruction has been shown
 *   hooks.paneToggled    (checkbox)       after a pane toggle changed and the
 *                                         grid was laid out again
 *   hooks.renderRequest  (body)           before POST /api/render; may add fields
 *   hooks.semMetrics     (text, metrics)  the line under the re-SEM pane; returns
 *                                         the text to show
 *   hooks.reportStats    (stats, result)  the summary's rows, [label, value,
 *                                         kind, title]; push more onto `stats`
 *   hooks.runStatus      ([text, kind], result)  the status line once a run is
 *                                         shown; returns the [text, kind] to show
 *
 * and on the registries the drawing and picking modules export:
 *
 *   palette.colourModes      name -> (record, extent) => [r, g, b]; the value of
 *                            an <option> the module appends to #colour-mode
 *   views.layoutViews        views to invalidate when the pane grid changes
 *   inspector.pickKinds      kinds of thing the pointer can pick, tried first
 *   inspector.instanceLines  (record, line) => void, more rows for a filament
 *   projection.overlays      (ctx, view) => void, drawn after the crossings
 *   depth.markSources        (view) => [marker], more 3-D markers; with
 *   depth.markKeys           the option names a marker rebuild follows
 *
 * The page's own functions a module builds on -- `run`, `annotate`,
 * `renderSem` -- are exported by app.js, and a module imports the page's
 * modules by absolute URL ("/core.js"), which resolves to the same instances
 * the page holds.
 */

export const hooks = {
  annotate: [],
  result: [],
  paneToggled: [],
  renderRequest: [],
  semMetrics: [],
  reportStats: [],
  runStatus: [],
};

/** Call every function on one seam. */
export function call(name, ...args) {
  for (const fn of hooks[name]) fn(...args);
}

/** Pass a value through every function on one seam, keeping what each returns. */
export function pipe(name, value, ...args) {
  for (const fn of hooks[name]) value = fn(value, ...args);
  return value;
}

/** Import and install the modules the server named. */
export async function load(info) {
  for (const url of info.web_extensions || []) {
    const module = await import(url);
    if (typeof module.install === "function") await module.install(info);
  }
}
