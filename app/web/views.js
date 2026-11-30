/** The three panes: which are shown, how they are sliced, and how they link.
 *
 * Display only. Nothing here calls the API or can reach a reconstruction --
 * the level range, the pane split and the shared pan/zoom are all ways of
 * looking at a result that is already fixed.
 */
import { ProjectionView } from "./view2d.js";
import { DepthView } from "./view3d.js";
import { $ } from "./core.js";

export const projection = new ProjectionView($("#canvas2d"));
export const depth = new DepthView($("#canvas3d"));
// the re-rendered SEM is the same 2-D viewer with the overlays switched off,
// so the two images are always shown at the same place and magnification
export const resem = new ProjectionView($("#canvasSem"));
resem.setOptions({ showInstances: false, showCrossings: false, showGrazing: false });
projection.emptyText = ["no scene loaded",
                       "choose your instances under Scene, then Reconstruct"];
resem.emptyText = ["not re-rendered yet",
                   "reconstruct, then press render in this pane"];
/** Every view whose layout follows the pane grid. An extension pushes the
 *  views of the panes it adds, and they are laid out again with the rest. */
export const layoutViews = [projection, resem, depth];

let syncing = false;
const link = (to) => (view) => {
  if (syncing) return;
  syncing = true;
  to.syncView(view);
  syncing = false;
};
projection.onView = link(resem);
resem.onView = link(projection);

/** One option patch into every pane that should honour it. */
export function setAll(patch) {
  projection.setOptions(patch);
  resem.setOptions(patch);
  depth.setOptions(patch);
}

/** The layer bar spans both views, so its range lives here, not in a view. */
export function syncLayerBar(result) {
  const max = result ? result._layerMax : 0;
  for (const id of ["#layer-from", "#layer-to"]) {
    const slider = $(id);
    slider.max = max;
    slider.value = id === "#layer-from" ? 0 : max;
  }
  applyLayerFocus();
}

export function applyLayerFocus() {
  const from = Number($("#layer-from").value);
  const to = Number($("#layer-to").value);
  const range = [Math.min(from, to), Math.max(from, to)];
  const mode = $("#layer-mode").value;
  const total = Number($("#layer-to").max) + 1;
  $("#layer-readout").textContent = mode === "all"
    ? `all ${total}` : `${range[0]} – ${range[1]} of ${total}`;
  projection.setOptions({ layerMode: mode, layerRange: range });
  depth.setOptions({ layerMode: mode, layerRange: range });
}

/** Which panes are on, and how the grid splits between them. */
export function applyPanes() {
  const boxes = [...document.querySelectorAll(".pane-toggle")];
  const on = boxes.filter((box) => box.checked);
  if (!on.length) { boxes[0].checked = true; return applyPanes(); }
  for (const box of boxes) $(`#${box.value}`).classList.toggle("hidden", !box.checked);
  $("#panes").dataset.count = String(on.length);
  for (const view of layoutViews) view.invalidate();
}

