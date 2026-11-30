/** The controller: catalog -> controls -> run -> views.
 *
 * What is left here is the sequence a session actually follows -- load a
 * scene, reconstruct it, show it, write it out -- plus the one place every
 * listener is attached. The panels that hang off that sequence own themselves:
 * controls.js, presets.js, grouping.js, inspector.js, views.js. An extension
 * the server names is loaded at boot and hangs on the seams extensions.js
 * lists; `run`, `annotate` and `renderSem` are exported for it to build on.
 */
import { $, state, setStatus, setBusy, api, post, formatLength } from "./core.js";
import { projection, depth, resem, applyPanes, applyLayerFocus,
         syncLayerBar } from "./views.js";
import * as controls from "./controls.js";
import * as presets from "./presets.js";
import * as grouping from "./grouping.js";
import * as extensions from "./extensions.js";
import { makeInspectable, applyPickMode, clearSelection, setHighlight,
         showInspector } from "./inspector.js";

/* -- scene ---------------------------------------------------------------- */

async function loadScene() {
  const path = state.settings.scene_path;
  if (!path) return null;
  setStatus("loading instances…", "busy");
  setBusy(true);
  try {
    const query = `path=${encodeURIComponent(path)}`
      + `&image=${encodeURIComponent(state.settings.image_path || "")}`;
    const scene = await api(`/api/scene?${query}`);
    state.scene = scene;
    $("#scene-info").textContent =
      `${scene.name} — ${scene.n_instances} instances, ${scene.n_points} points, `
      + `${scene.width}×${scene.height} px, from ${scene.source_kind}`
      + `${scene.has_image ? ", grayscale found" : ", no grayscale"}`;
    $("#scene-notes").textContent = (scene.notes || []).join(" · ");
    // offer the detected scale, but never overwrite a value already typed
    const field = $("#p-pixel_size_nm");
    if (field && scene.pixel_size_nm && !Number(state.settings.pixel_size_nm)) {
      state.settings.pixel_size_nm = scene.pixel_size_nm;
      for (const input of field.parentElement.querySelectorAll("input")) {
        input.value = scene.pixel_size_nm;
      }
    }
    projection.setScene({ width: scene.width, height: scene.height },
                        scene.has_image ? `/api/image?${query}` : null);
    setStatus(`${scene.n_instances} instances loaded`);
    presets.refreshPresets();
    return scene;
  } catch (error) {
    state.scene = null;
    $("#scene-info").textContent = "";
    setStatus(error.message, "error");
    return null;
  } finally {
    setBusy(false);
  }
}

/* -- run ------------------------------------------------------------------ */

export function annotate(result) {
  let zMin = Infinity, zMax = -Infinity, layerMax = 0, levelMax = 0;
  const levelOf = new Map();
  for (const record of result.instances) {
    // a height model with a height per point spans a range of heights
    const lo = record.z_profile ? Math.min(...record.z_profile) : record.z;
    const hi = record.z_profile ? Math.max(...record.z_profile) : record.z;
    if (lo < zMin) zMin = lo;
    if (hi > zMax) zMax = hi;
    if (record.layer > layerMax) layerMax = record.layer;
    if (record.level > levelMax) levelMax = record.level;
    levelOf.set(record.id, record.level);
  }
  result._extent = { zMin: Number.isFinite(zMin) ? zMin : 0,
                     zMax: Number.isFinite(zMax) ? zMax : 1,
                     layerMax: Math.max(1, layerMax),
                     levelMax: Math.max(1, levelMax) };
  // the slider slices by stack LEVEL, not by PLECTA's K: with no image evidence
  // K collapses to 1 for a film that is still hundreds of pixels thick
  result._layerOf = levelOf;
  result._layerMax = levelMax;
  // every crossing a filament takes part in, so its inspector counts what it
  // is on top of without walking all 400 crossings on every pointer move
  const byInstance = new Map();
  for (const crossing of result.crossings) {
    for (const id of [crossing.i, crossing.j]) {
      if (!byInstance.has(id)) byInstance.set(id, []);
      byInstance.get(id).push(crossing);
    }
  }
  result._crossingsOf = byInstance;
  extensions.call("annotate", result);
  return result;
}

/** Re-run only if the user asked for that, and never on top of a running job. */
function maybeRun() {
  if (!$("#auto-run").checked || !state.result) return;
  clearTimeout(state.autoTimer);
  state.autoTimer = setTimeout(() => run(), 120);
}

export async function run() {
  if (state.busy || !state.settings.scene_path) return;
  state.busy = true;
  $("#run").disabled = true;
  setBusy(true);
  setStatus("reconstructing…", "busy");
  const started = performance.now();
  try {
    const result = annotate(await post("/api/run", { settings: state.settings }));
    state.result = result;
    state.tunedParams = null;
    state.untunedMetrics = null;
    setHighlight(null);
    showInspector(null);
    projection.setResult(result);
    projection.setOptions({ scale: result.scale });
    resem.setOptions({ scale: result.scale });
    depth.setResult(result);
    syncLayerBar(result);
    renderReport(result);
    extensions.call("result", result);
    const wall = ((performance.now() - started) / 1000).toFixed(2);
    $("#timing").textContent =
      `${result.report.total_s.toFixed(2)} s compute, ${wall} s round trip`;
    // an extension may say the run is done with something wrong in it
    const [text, kind] = extensions.pipe("runStatus", ["done", ""], result);
    setStatus(text, kind);
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    state.busy = false;
    $("#run").disabled = false;
    setBusy(false);
  }
}

function renderReport(result) {
  const r = result.report;
  const violations = r.clearance_violations.length;
  const stats = [
    ["instances", r.n_instances, ""],
    ["crossings", r.n_crossings, ""],
    ["decided", r.n_decided, ""],
    ["abstained", r.n_abstained, r.n_abstained ? "warn" : ""],
    ["flipped", r.n_relations_flipped, r.n_relations_flipped ? "warn" : ""],
    ["raw cycles", r.n_precedence_cycles_raw, r.n_precedence_cycles_raw ? "warn" : ""],
    ["grazing", `${r.n_grazing_overlaps}${r.grazing_constrained ? "" : " (free)"}`,
      r.grazing_constrained ? "" : "warn"],
    ["K decided", r.n_layers, ""],
    ["stack levels", r.n_stack_levels, ""],
    ["thickness", formatLength(r.film_thickness_px), ""],
    // PLECTA's gate counts a pair closer in height than r_i + r_j where the
    // two meet: the true distance of two axes that cross, but for a grazing
    // pair, whose axes pass d apart, the tubes touch only below
    // sqrt((r_i + r_j)^2 - d^2), so the count can include pairs that clear
    // (on the reference annotation at the defaults, 189 counted, 170 that
    // interpenetrate in 3-D)
    ["interpenetrating", violations, violations ? "bad" : "",
      violations ? "wrong: this should be empty. Counted as pairs closer in "
        + "height than r_i + r_j where they meet: exact for crossings; a "
        + "grazing pair passes d apart and its tubes touch only below "
        + "√((r_i + r_j)² − d²), so some of these clear" : ""],
  ];
  // an extension's own stats: [label, value, kind, title] rows pushed here
  extensions.call("reportStats", stats, result);
  // A stat that is only amber or only red says nothing to a reader who cannot
  // separate the two, so the mark carries it in shape as well as in colour and
  // the title says which is which.
  const MARK = { warn: ["!", "worth a look"], bad: ["✗", "wrong: this should be empty"] };
  $("#report").innerHTML = stats
    .map(([label, value, kind, title]) => {
      const [glyph, markWhy] = MARK[kind] || ["", ""];
      const why = title || markWhy;
      const mark = glyph ? `<i class="mark" aria-hidden="true">${glyph}</i>` : "";
      return `<span class="stat ${kind}"${why ? ` title="${why}"` : ""}>`
        + `${mark}${label} <b>${value}</b></span>`;
    })
    .join("");
}

/* -- re-rendered SEM ------------------------------------------------------ */

/** Slider values on top of anything a tune left behind (detector bias, yield
 *  exponent and background have no sliders), so moving one slider overrides
 *  just that one and keeps the rest of the fit. */
function renderParams() {
  return {
    ...(state.tunedParams || {}),
    focus_depth: Number($("#sem-focus").value),
    defocus: Number($("#sem-defocus").value),
    shadow_depth: Number($("#sem-shadow").value),
    noise: Number($("#sem-noise").value),
    match_input: $("#sem-match").checked,
  };
}

async function tuneSem() {
  if (!state.result) { setStatus("run a reconstruction first", "error"); return; }
  const button = $("#sem-tune");
  button.disabled = true;
  setBusy(true);
  setStatus("fitting the appearance model to the input…", "busy");
  try {
    const fit = await post("/api/tune", { settings: state.settings, render: renderParams() });
    state.tunedParams = fit.params;
    // reflect the fit in the sliders that exist
    $("#sem-focus").value = fit.params.focus_depth;
    $("#sem-defocus").value = fit.params.defocus;
    $("#sem-shadow").value = fit.params.shadow_depth;
    state.untunedMetrics = fit.before;
    await renderSem();
    setStatus(`tuned: r ${fit.before.pearson_r} → ${fit.after.pearson_r}`);
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    button.disabled = false;
    setBusy(false);
  }
}

export async function renderSem() {
  if (!state.result) { setStatus("run a reconstruction first", "error"); return; }
  const button = $("#sem-render");
  button.disabled = true;
  setBusy(true);
  setStatus("re-rendering…", "busy");
  try {
    const body = { settings: state.settings, render: renderParams() };
    extensions.call("renderRequest", body);
    const response = await fetch("/api/render", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) throw new Error((await response.json()).error || response.statusText);
    const metrics = JSON.parse(response.headers.get("X-Resem-Metrics") || "{}");
    const blob = await response.blob();
    if (state.semUrl) URL.revokeObjectURL(state.semUrl);
    state.semUrl = URL.createObjectURL(blob);
    const scene = state.result.scene;
    resem.setScene({ width: scene.width, height: scene.height }, state.semUrl);
    resem.syncView(projection.view);
    // after a tune, r is an in-sample fit: show the untuned score beside it
    const untuned = state.untunedMetrics;
    const text = metrics.pearson_r === undefined ? ""
      : `vs input:  r ${metrics.pearson_r}   RMSE ${metrics.rmse}   MAE ${metrics.mae}`
        + (untuned ? `    (untuned r ${untuned.pearson_r} — tuned r is an in-sample fit)` : "");
    $("#sem-metrics").textContent = extensions.pipe("semMetrics", text, metrics);
    setStatus("re-rendered");
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    button.disabled = false;
    setBusy(false);
  }
}

/* -- export --------------------------------------------------------------- */

async function exportFiles() {
  const formats = [...document.querySelectorAll(".export-format:checked")].map((i) => i.value);
  if (!formats.length || !state.result) {
    setStatus("nothing to export", "error");
    return;
  }
  setStatus("writing…", "busy");
  setBusy(true);
  try {
    const info = await post("/api/export", {
      settings: state.settings,
      formats,
      out_dir: $("#export-dir").value.trim() || null,
      tube_sides: Number($("#tube-sides").value),
      render: renderParams(),
    });
    $("#export-info").textContent = `${info.files.length} file(s) → ${info.out_dir}`;
    setStatus("exported");
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    setBusy(false);
  }
}

/* -- wiring --------------------------------------------------------------- */

$("#run").addEventListener("click", run);
$("#sem-render").addEventListener("click", renderSem);
$("#sem-tune").addEventListener("click", tuneSem);
$("#export").addEventListener("click", exportFiles);
// one listener for every pane toggle, including those an extension adds later
document.addEventListener("change", (event) => {
  const box = event.target;
  if (!(box instanceof HTMLInputElement) || !box.classList.contains("pane-toggle")) return;
  applyPanes();
  if (box.value === "paneSem" && box.checked && !state.semUrl) renderSem();
  extensions.call("paneToggled", box);
});

// display-only controls: they touch the views and nothing else
$("#show-image").addEventListener("change", (e) => projection.setOptions({ showImage: e.target.checked }));
$("#show-instances").addEventListener("change", (e) => {
  projection.setOptions({ showInstances: e.target.checked });
  applyPickMode();
});
$("#show-crossings").addEventListener("change", (e) => {
  projection.setOptions({ showCrossings: e.target.checked });
  depth.setOptions({ showCrossings: e.target.checked });
  applyPickMode();
});
$("#show-grazing").addEventListener("change", (e) => {
  projection.setOptions({ showGrazing: e.target.checked });
  depth.setOptions({ showGrazing: e.target.checked });
  applyPickMode();
});
$("#colour-mode").addEventListener("change", (e) => {
  depth.setOptions({ colourMode: e.target.value });
  projection.setOptions({ colourMode: e.target.value });
});
$("#z-scale").addEventListener("input", (e) => depth.setOptions({ zScale: Number(e.target.value) }));
$("#tube-sides").addEventListener("change", (e) => depth.setOptions({ sides: Number(e.target.value) }));
$("#reset-view").addEventListener("click", () => depth.resetView());
$("#layer-mode").addEventListener("change", applyLayerFocus);
$("#layer-from").addEventListener("input", applyLayerFocus);
$("#layer-to").addEventListener("input", applyLayerFocus);
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape") clearSelection();
  if (event.key === "f" && document.activeElement.tagName !== "INPUT") projection.fit();
});

(async function boot() {
  try {
    const info = await api("/api/catalog");
    state.catalog = info.catalog;
    state.settings = { ...info.defaults };
    await extensions.load(info);
    controls.build({
      // a path is only worth acting on once it names something loadable
      onPath: async () => { if (state.settings.scene_path) await loadScene(); },
      onSetting: maybeRun,
    });
    presets.init({ onLoaded: maybeRun });
    grouping.init();
    applyPanes();
    makeInspectable(projection, $("#canvas2d"));
    makeInspectable(depth, $("#canvas3d"));
    makeInspectable(resem, $("#canvasSem"));
    applyPickMode();
    presets.refreshPresets();
    if (!depth.ready) setStatus("WebGL2 unavailable: the depth view is disabled", "error");
    else setStatus("pick a scene");
  } catch (error) {
    setStatus(error.message, "error");
  }
})();
