/** Adapting PLECTA's grouping to a domain, as a job the page polls.
 *
 * Distinct from "tune to input", which fits the RENDER to a grayscale image.
 * This changes which arms continue into which, takes minutes, and runs in a
 * thread on the server -- so the page starts it and asks how it is getting on
 * rather than waiting on a request.
 */
import { $, state, setStatus, api, post } from "./core.js";
import { wireCollapse } from "./controls.js";
import { savePreset, slugify } from "./presets.js";

export function init() {
  // Panels written into index.html rather than generated from CATALOG need the
  // fold behaviour attached explicitly; each carries a data-group, so
  // restoreCollapse remembers them across a reload like the generated ones.
  // Every section with a data-group is wired, so a panel added to the markup
  // later folds without extra code. wireCollapse is idempotent, so the
  // generated sections are unaffected however many times this runs.
  for (const section of document.querySelectorAll("section.block[data-group]")) {
    wireCollapse(section);
  }
  $("#tune-add").addEventListener("click", addFolder);
  $("#tune-add-pair").addEventListener("click", addPair);
  $("#tune-clear").addEventListener("click", clearScenes);
  $("#tune-run").addEventListener("click", startTune);
}

const tuneState = { scenes: [], timer: null };

const leaf = (p) => String(p).split(/[\\/]/).pop();

function tuneScenesLabel() {
  // an entry is either a folder path or an explicit [mask, ground truth] pair
  $("#tune-scenes").textContent = tuneState.scenes.length
    ? tuneState.scenes
        .map((s) => (Array.isArray(s) ? `${leaf(s[0])} + ${leaf(s[1])}` : leaf(s)))
        .join(", ")
    : "none chosen";
}

function pollTune() {
  clearInterval(tuneState.timer);
  tuneState.timer = setInterval(async () => {
    let job;
    try { job = await api("/api/tune-grouping-status"); } catch { return; }
    $("#tune-log").textContent = (job.log || []).join("\n");
    $("#tune-log").scrollTop = $("#tune-log").scrollHeight;
    if (job.state === "running") {
      const secs = job.started ? Math.round(Date.now() / 1000 - job.started) : 0;
      $("#tune-status").textContent = `tuning… ${secs}s`;
      return;
    }
    clearInterval(tuneState.timer);
    $("#tune-run").disabled = false;
    if (job.state === "error") {
      $("#tune-status").textContent = job.error || "tuning failed";
      return;
    }
    showTuneResult(job.result);
  }, 1000);
}

function showTuneResult(result) {
  if (!result) return;
  const host = $("#tune-result");
  if (!result.accept) {
    $("#tune-status").textContent = "no improvement on held-out folds";
    host.innerHTML = `<div class="help">Tuning did not beat the release
      parameters on the held-out folds, so no configuration was written.
      More annotated images usually fixes this.</div>`;
    return;
  }
  $("#tune-status").textContent =
    `validation ${result.frozen_validation} → ${result.tuned_validation}`;
  const rows = Object.entries(result.changed || {})
    .map(([k, [a, b]]) => `<div><code>${k}</code> ${fmt(a)} → ${fmt(b)}</div>`)
    .join("");
  // A tiled validation score ranks candidates; it is NOT an estimate of
  // performance -- measured against real held-out images it has been wrong in
  // both directions. Saying so here stops the number being read as accuracy.
  const caveat = result.tiled
    ? `<div class="help">Validation came from tiles of a single image: use it
       to compare configurations, not as an expected score. Two or more
       annotated images give a trustworthy number.</div>` : "";
  const thin = result.selection_trusted ? "" :
    `<div class="help">Only ${result.validation_pairs} validation pairs —
     weakly evidenced. More annotated images would firm this up.</div>`;
  host.innerHTML = `<div class="help">${Object.keys(result.changed || {}).length}
    parameters moved, ${result.evaluations} evaluations on ${result.workers}
    workers.</div>${rows}${caveat}${thin}
    <button id="tune-apply">Use this configuration</button>`;
  $("#tune-apply").addEventListener("click", () => {
    state.settings.grouping_config_path = result.config_path;
    const field = document.querySelector('[data-name="grouping_config_path"] input');
    if (field) field.value = result.config_path;
    setStatus("tuned grouping configuration applied — reconstruct to use it");
  });
  // Saving is not left to be remembered: a tune costs minutes, and a
  // configuration nobody named is one nobody finds again. The set goes into
  // the folder that was tuned, beside the images it was tuned on.
  const name = tuneState.name
    || `tuned ${new Date().toISOString().slice(0, 10)}`;
  savePreset(name, {
    dir: tuneState.folder,
    config_path: result.config_path,
    tuning: {
      frozen_validation: result.frozen_validation,
      tuned_validation: result.tuned_validation,
      validation_pairs: result.validation_pairs,
      selection_trusted: result.selection_trusted,
      tiled: result.tiled,
      evaluations: result.evaluations,
      changed: result.changed,
    },
  });
}

const fmt = (v) => (typeof v === "number" && !Number.isInteger(v)
  ? v.toFixed(4) : String(v));


/** A folder holding a mask and its ground truth, discovered by convention. */
async function addFolder() {
  try {
    const picked = await post("/api/pick", { kind: "folder" });
    if (picked.path && !tuneState.scenes.includes(picked.path)) {
      tuneState.scenes.push(picked.path);
      tuneScenesLabel();
    }
  } catch (error) { setStatus(error.message, "error"); }
}


/** A mask and its ground truth named explicitly, for annotations that do
 *  not live one scene per folder. */
async function addPair() {
  try {
    const mask = await post("/api/pick", { kind: "mask" });
    if (!mask.path) return;
    const gt = await post("/api/pick", { kind: "gt", start: mask.path });
    if (!gt.path) return;
    tuneState.scenes.push([mask.path, gt.path]);
    tuneScenesLabel();
  } catch (error) { setStatus(error.message, "error"); }
}


function clearScenes() {
  tuneState.scenes = [];
  tuneScenesLabel();
  $("#tune-result").innerHTML = "";
  $("#tune-log").textContent = "";
  $("#tune-status").textContent = "";
}


async function startTune() {
  if (!tuneState.scenes.length) {
    $("#tune-status").textContent = "choose at least one annotated scene folder";
    return;
  }
  // write the config beside the first input, whichever form it took, under the
  // name the set will be saved as -- otherwise a second tune of one folder
  // silently overwrites the first
  const first = tuneState.scenes[0];
  const folder = Array.isArray(first)
    ? String(first[0]).replace(/[\\/][^\\/]*$/, "")
    : String(first).replace(/[\\/]+$/, "");
  const wanted = $("#tune-preset-name").value.trim();
  const out = wanted ? `${folder}/plecta_tuned_${slugify(wanted)}.yaml`
                     : `${folder}/plecta_tuned.yaml`;
  tuneState.folder = folder;
  tuneState.name = wanted;
  $("#tune-run").disabled = true;
  $("#tune-result").innerHTML = "";
  $("#tune-status").textContent = "starting…";
  try {
    await post("/api/tune-grouping", {
      scenes: tuneState.scenes, out,
      budget: Number($("#tune-budget").value) || 300,
    });
    pollTune();
  } catch (error) {
    $("#tune-status").textContent = error.message;
    $("#tune-run").disabled = false;
  }
}

