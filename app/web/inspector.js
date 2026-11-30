/** What the pointer picks, and the panel that explains it.
 *
 * Two things are inspectable and never both at once: a crossing while its
 * markers are drawn, a whole filament when they are not. Everything shown is
 * read off the result already in hand -- no request, and nothing the
 * reconstruction did not already decide.
 *
 * Each pickable kind is one entry of a table, and an extension may put its
 * own in front (`pickKinds`). A kind says when it owns the pointer, how a view
 * finds one of it under the pointer, how it becomes the selection, how it is
 * explained, and how to tell whether a hit is the one already selected.
 */
import { css, pairColour } from "./palette.js";
import { $, state, formatLength } from "./core.js";
import { setAll } from "./views.js";

/** One row of a panel: a label, a value, and how alarmed to be about it. */
export const row = (label, value, cls = "") =>
  `<div class="row"><span>${label}</span><b class="${cls}">${value}</b></div>`;

/** Show a finished panel beside the pointer. Every inspector ends this way. */
export function present(node, html, x, y, pinned) {
  node.innerHTML = html;
  node.classList.remove("hidden");
  node.classList.toggle("pinned", pinned);
  placeInspector(node, x, y);
}

/** Kinds of thing the pointer can pick, an extension's first: the first whose
 *  `active()` says yes owns the pointer. Each is
 *
 *    { label, title,                 the #pick-mode text and its tooltip
 *      active(),                     whether this kind is what the pointer picks now
 *      probe(view, clientX, clientY) the hit under the pointer in one view, or null
 *      select(hit, pinned),          make it (or null) the shared selection
 *      show(hit, clientX, clientY, pinned)   explain it beside the pointer
 *      selected(),                   whether a selection of this kind exists
 *      unchanged(hit),               whether a hover hit is the current selection
 *      pinnedSame(hit),              whether a click hit is the pinned selection
 *      clear() }                     drop this kind's own state, views untouched
 *
 *  `select(null)` of the built-in kinds clears every kind's state, so one
 *  selection exists at a time whatever kind it is. */
export const pickKinds = [];

/** More rows for the filament inspector: `(record, line)`, called after the
 *  built-in rows, where `line(label, value, cls)` adds one. */
export const instanceLines = [];

const CROSSING = {
  label: "hover: crossings",
  title: "untick crossings and grazing to inspect whole filaments instead",
  active: () => $("#show-crossings").checked || $("#show-grazing").checked,
  probe: (view, x, y) => view.pick(x, y),
  select: (hit, pinned) => setHighlight(hit, pinned),
  show: (hit, x, y, pinned) => showInspector(hit, x, y, pinned),
  selected: () => Boolean(state.pick),
  unchanged: (hit) => hit === state.pick,
  pinnedSame: (hit) => state.pick && hit.i === state.pick.i && hit.j === state.pick.j
    && hit.x === state.pick.x && hit.y === state.pick.y,
  clear: () => { state.pick = null; },
};

const INSTANCE = {
  label: "hover: filaments",
  title: "tick crossings to go back to inspecting crossings",
  active: () => $("#show-instances").checked,
  // both 2-D and 3-D can pick a filament; the re-SEM pane draws no overlays,
  // so its pick finds nothing, which is the right answer there
  probe: (view, x, y) => (view.pickInstance ? view.pickInstance(x, y) : null),
  select: (hit, pinned) => setInstance(hit, pinned),
  show: (hit, x, y, pinned) => showInstanceInspector(hit, x, y, pinned),
  selected: () => state.instance !== null,
  unchanged: (hit) => (hit ? hit.id : null) === state.instance,
  pinnedSame: (hit) => hit.id === state.instance,
  clear: () => { state.instance = null; },
};

const allKinds = () => [...pickKinds, CROSSING, INSTANCE];

/** What the pointer picks follows what is on screen: crossing markers while
 *  they are drawn, whole filaments when they are not. Picking something
 *  invisible would be a trap, and picking both at once an ambiguity. */
function pickKind() {
  return allKinds().find((kind) => kind.active()) || null;
}

export function applyPickMode() {
  const kind = pickKind();
  const node = $("#pick-mode");
  node.textContent = kind ? kind.label : "hover: nothing drawn";
  node.title = kind ? kind.title : "nothing is drawn to pick";
  // a selection of the kind that just stopped being pickable has to go, or it
  // stays lit with nothing left to release it
  if (allKinds().some((other) => other !== kind && other.selected())) clearSelection();
}

function clearKinds() {
  for (const kind of allKinds()) kind.clear();
}

/** Hovering explores, clicking pins. Both views share one selection, so a
 *  crossing picked in the projection lights up in the depth view too. */
export function setHighlight(crossing, pinned = false) {
  clearKinds();
  state.pick = crossing;
  state.pinned = pinned && Boolean(crossing);
  setAll({ highlight: crossing, instance: null });
}

/** The same selection, for one whole filament rather than one crossing. */
function setInstance(record, pinned = false) {
  clearKinds();
  state.instance = record ? record.id : null;
  state.pinned = pinned && Boolean(record);
  setAll({ highlight: null, instance: state.instance });
}

export function clearSelection() {
  setHighlight(null);
  showInspector(null);
}

function relatedCount(crossing) {
  if (!state.result || crossing.cycle === null || crossing.cycle === undefined) return 0;
  return state.result.crossings.filter((c) => c.cycle === crossing.cycle).length - 1;
}

/** A rod number written in the colour its rod is drawn in, so "rod 100 is on
 *  top of rod 150" can be read straight off the picture. */
export function rodNumber(crossing, id) {
  const colour = pairColour(crossing, id);
  return colour === null ? `${id}`
    : `<span class="rod" style="color:${css(colour)}">${id}</span>`;
}

/** Put a panel beside the pointer without letting it fall off the window. */
function placeInspector(node, x, y) {
  const box = node.getBoundingClientRect();
  const left = Math.min(x + 16, window.innerWidth - box.width - 12);
  const top = Math.min(y + 16, window.innerHeight - box.height - 12);
  node.style.left = `${Math.max(8, left)}px`;
  node.style.top = `${Math.max(8, top)}px`;
}

export function showInspector(crossing, x, y, pinned) {
  const node = $("#inspector");
  if (!crossing) { node.classList.add("hidden"); return; }
  const grazing = crossing.kind === "grazing";
  const rows = [];
  const line = (label, value, cls = "") => rows.push(row(label, value, cls));

  if (grazing) {
    line("kind", "grazing overlap");
    line("evidence", "none read", "abstain");
  } else {
    // the score is what decided and what weighted the ordering; p is a
    // monotone relabelling of it, uncalibrated (held-out ECE ~0.21) and
    // kept only for the export schema
    const threshold = state.result && state.result.report
      ? state.result.report.abstain_threshold : null;
    line("evidence score s",
         crossing.score === null || crossing.score === undefined
           ? "—"
           : crossing.score.toFixed(3)
             + (threshold === null || threshold === undefined
                  ? "" : ` (threshold ${threshold})`));
    line("evidence", crossing.abstain ? "abstained" : "decided",
         crossing.abstain ? "abstain" : "");
  }
  if (crossing.over !== null) {
    line("on top", `rod ${rodNumber(crossing, crossing.over)}`);
    line("underneath", `rod ${rodNumber(crossing,
         crossing.over === crossing.i ? crossing.j : crossing.i)}`);
  } else {
    line("on top", "not claimed", "abstain");
  }
  if (crossing.flipped) line("global order", "OVERRULED the evidence", "flip");

  let verdict = "";
  if (crossing.flipped) {
    const kin = relatedCount(crossing);
    // An exact maximum-weight order never reverses a relation that lies on no
    // cycle; PLECTA solves a component exactly only up to 14 filaments
    // (exact_max_nodes) and greedily above, so a flip off every cycle is the
    // greedy order's, and "cheapest" is certain only in a small component.
    verdict = kin
      ? `<div class="verdict flip">Flipped. The local reading contradicts
         ${kin} other relation${kin === 1 ? "" : "s"} it is tangled with —
         they cannot all be true with one height per filament, so the order
         reversed the set it found cheapest (the cheapest for certain only
         where at most 14 filaments are ordered together; more are ordered
         greedily). The others are ringed in violet.</div>`
      : `<div class="verdict flip">Flipped, though no cycle contains it, so
         an exact order would have kept it: its component holds more than 14
         filaments and is ordered greedily, and the greedy order reversed
         it.</div>`;
  } else if (crossing.abstain && !grazing) {
    verdict = `<div class="verdict abstain">The evidence margin |s| fell
      below the decision threshold, so no side was claimed. The two rods
      are still separated in z.</div>`;
  } else if (grazing) {
    verdict = `<div class="verdict">These two overlap in projection without
      their centrelines crossing, so there is no shared core where the
      evidence is read, and nothing is asked of the image. Some such pairs are
      crossings the 2-D pieces broke apart; PLECTA's grazing_evidence, not
      offered here, reads them where the strokes come closest.</div>`;
  }

  present(node, `<h4>rods ${rodNumber(crossing, crossing.i)} × `
    + `${rodNumber(crossing, crossing.j)}</h4>`
    + rows.join("")
    + verdict
    + `<div class="hint">the two rods are drawn in these colours &middot; `
    + `${pinned ? "click again to release" : "click to keep this open"}</div>`,
    x, y, pinned);
}

/** Everything worth knowing about one instance, read off the result -- no
 *  request, and nothing the reconstruction did not already decide. */
function instanceFacts(record) {
  const related = state.result._crossingsOf.get(record.id) || [];
  let over = 0, under = 0, undecided = 0, grazing = 0;
  const neighbours = new Set();
  for (const crossing of related) {
    neighbours.add(crossing.i === record.id ? crossing.j : crossing.i);
    if (crossing.kind === "grazing") { grazing++; continue; }
    if (crossing.abstain || crossing.over === null) undecided++;
    else if (crossing.over === record.id) over++;
    else under++;
  }
  const points = record.xy;
  const last = points[points.length - 1];
  const span = points.length > 1
    ? Math.hypot(last[0] - points[0][0], last[1] - points[0][1]) : 0;
  return { over, under, undecided, grazing, neighbours: neighbours.size,
           crossings: over + under + undecided, span,
           // how far from straight it runs: 1.00 is a ruler, 1.30 a curl
           tortuosity: span > 1e-6 ? record.length / span : null };
}

function showInstanceInspector(record, x, y, pinned) {
  const node = $("#inspector");
  if (!record) { node.classList.add("hidden"); return; }
  const facts = instanceFacts(record);
  const extent = state.result._extent;
  const fixed = state.settings.radius_source === "fixed";
  const noWidth = record.width === null || record.width === undefined;
  const rows = [];
  const line = (label, value, cls = "") => rows.push(row(label, value, cls));

  line("skeleton length", formatLength(record.length));
  line("end to end", formatLength(facts.span));
  line("tortuosity", facts.tortuosity === null ? "—"
       : facts.tortuosity.toFixed(3));
  line("centreline points", record.n_points);
  // the measured width and the radius the run used are different numbers the
  // moment a fixed radius is chosen, and quoting only one would mislead
  line("mean width", noWidth ? "not annotated" : formatLength(record.width),
       noWidth ? "abstain" : "");
  line(`radius used${fixed ? " (fixed)" : ""}`, formatLength(record.radius));
  if (record.z_profile) {
    // a height per point: a filament spans a range of heights, and its one
    // number is the mean of them
    line("height z (mean)", formatLength(record.z));
    line("height range",
         `${formatLength(Math.min(...record.z_profile))} \u2013 `
         + `${formatLength(Math.max(...record.z_profile))}`);
  } else {
    line("height z", formatLength(record.z));
  }
  line("stack level", `${record.level} of 0–${extent.levelMax}`);
  line("K layer", `${record.layer} of 0–${extent.layerMax}`);
  line("crossings", `${facts.crossings}`);
  line("on top / under", `${facts.over} / ${facts.under}`);
  if (facts.undecided) line("undecided", `${facts.undecided}`, "abstain");
  if (facts.grazing) line("grazing overlaps", `${facts.grazing}`);
  line("touches", `${facts.neighbours} filament${facts.neighbours === 1 ? "" : "s"}`);
  for (const more of instanceLines) more(record, line);

  // stack level and K get confused constantly; say which is which right where
  // the two numbers are sitting side by side
  const verdict = record.level === record.layer
    ? `<div class="verdict">Stack level is the depth the solved film actually
       has; K is PLECTA's layer count from evidence-decided relations only.
       They agree here.</div>`
    : `<div class="verdict">Stack level ${record.level} is the depth the solved
       film actually has. K layer ${record.layer} counts only the relations the
       evidence decided &mdash; the two differ wherever crossings abstained.</div>`;

  present(node, `<h4>filament ${record.id}</h4>` + rows.join("") + verdict
    + `<div class="hint">${pinned ? "click again to release"
        : "click to keep this open"}</div>`, x, y, pinned);
}

/** Wire one view's canvas to the shared selection. */
export function makeInspectable(view, canvas) {
  // with nothing drawn to pick, the pointer picks as it did for crossings:
  // the view's own pick, which finds nothing, and a hover that clears
  const kindNow = () => pickKind() || CROSSING;
  const probe = (event) => kindNow().probe(view, event.clientX, event.clientY);

  canvas.addEventListener("pointermove", (event) => {
    if (event.buttons) return;                 // do not fight a drag
    if (state.pinned) return;
    const kind = kindNow();
    const hit = probe(event);
    if (!kind.unchanged(hit)) kind.select(hit, false);
    kind.show(hit, event.clientX, event.clientY, false);
  });
  canvas.addEventListener("pointerleave", () => {
    if (state.pinned) return;
    kindNow().select(null, false);
    showInspector(null);
  });
  canvas.addEventListener("click", (event) => {
    const kind = kindNow();
    const hit = probe(event);
    if (!hit) { clearSelection(); return; }
    if (kind.pinnedSame(hit) && state.pinned) { clearSelection(); return; }
    kind.select(hit, true);
    kind.show(hit, event.clientX, event.clientY, true);
  });
}

