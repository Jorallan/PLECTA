/** Saved parameter sets: the panel, and what loading one is allowed to do.
 *
 * A set is parameters plus, where a tune produced one, PLECTA's tuned grouping
 * configuration -- saved INSIDE the dataset folder so it travels with the
 * images it was tuned on rather than living in an application folder the next
 * machine will not have. Loading one restores parameters and never repoints
 * the app at somebody else's data: which images are open stays the user's.
 */
import { $, state, setStatus, api, post } from "./core.js";
import { reflectSettings, applyVisibility } from "./controls.js";

// supplied by the app at boot: a set has been applied to the settings
let onLoaded = () => {};

export function init(handlers) {
  onLoaded = handlers.onLoaded;
  $("#preset-save").addEventListener("click", () => savePreset($("#preset-name").value));
  $("#preset-refresh").addEventListener("click", refreshPresets);
  $("#preset-browse").addEventListener("click", browseForFolder);
}

/** Offer sets from a folder the user knows about and the scene does not. */
async function browseForFolder() {
  const button = $("#preset-browse");
  button.disabled = true;
  try {
    const picked = await post("/api/pick", {
      kind: "preset_dir", start: state.settings.scene_path,
    });
    if (picked.path && !presetState.extra.includes(picked.path)) {
      presetState.extra.push(picked.path);
    }
    await refreshPresets();
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    button.disabled = false;
  }
}

const presetState = { extra: [], items: [] };

const escapeHtml = (text) => String(text).replace(/[&<>"']/g, (ch) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));

/** A filename stem from a display name; mirrors `presets.slug` on the server
 *  so the tuner writes its YAML where the set will look for it. */
export const slugify = (name) => String(name).replace(/[^a-zA-Z0-9]+/g, "-")
  .replace(/^-+|-+$/g, "").toLowerCase() || "set";

export async function refreshPresets() {
  const query = new URLSearchParams();
  query.set("scene", state.settings.scene_path || "");
  query.set("image", state.settings.image_path || "");
  for (const folder of presetState.extra) query.append("extra", folder);
  try {
    const info = await api(`/api/presets?${query}`);
    presetState.items = info.presets;
    $("#preset-where").textContent = info.folders.length
      ? `looked in: ${info.folders.join("  ·  ")}`
      : "no folder to look in yet — load a scene, or use “Look in…”";
    renderPresets();
  } catch (error) {
    setStatus(error.message, "error");
  }
}

function renderPresets() {
  const host = $("#preset-list");
  if (!presetState.items.length) {
    host.innerHTML = `<div class="help">No saved sets here yet. Tune, or save
      the parameters you have now.</div>`;
    return;
  }
  host.innerHTML = presetState.items.map((entry, index) => {
    const when = String(entry.created || "").replace("T", " ").slice(0, 16);
    const parts = [];
    if (entry.n_settings) parts.push(`${entry.n_settings} parameters`);
    if (entry.grouping_config_path) {
      parts.push(entry.grouping_config_missing
        ? "<b class='bad'>grouping config missing</b>" : "tuned grouping");
    }
    const validation = entry.tuning ? entry.tuning.tuned_validation : undefined;
    if (validation !== undefined && validation !== null) {
      parts.push(`validation ${validation}`);
    }
    // a loose YAML the tuner left behind is offered too, and says so: it
    // carries a grouping configuration and no parameters
    if (entry.source === "config") parts.push("from the tuner, unnamed");
    return `<div class="preset">
      <div class="preset-head"><b>${escapeHtml(entry.name)}</b>
        <span>${escapeHtml(when)}</span></div>
      <div class="help">${parts.join(" · ") || "configuration only"}</div>
      <div class="row">
        <button data-preset-load="${index}">Load</button>
        ${entry.source === "set"
          ? `<button data-preset-delete="${index}">Delete</button>` : ""}
      </div>
    </div>`;
  }).join("");
  for (const button of host.querySelectorAll("[data-preset-load]")) {
    button.addEventListener("click",
      () => loadPreset(presetState.items[Number(button.dataset.presetLoad)]));
  }
  for (const button of host.querySelectorAll("[data-preset-delete]")) {
    button.addEventListener("click",
      () => deletePreset(presetState.items[Number(button.dataset.presetDelete)]));
  }
}

function loadPreset(entry) {
  if (!entry) return;
  Object.assign(state.settings, entry.settings || {});
  if (entry.grouping_config_path && !entry.grouping_config_missing) {
    state.settings.grouping_config_path = entry.grouping_config_path;
  }
  reflectSettings();
  applyVisibility();
  if (entry.grouping_config_missing) {
    setStatus(`“${entry.name}”: parameters loaded, but its grouping `
              + "configuration is no longer in the set folder", "error");
  } else {
    const n = Object.keys(entry.settings || {}).length;
    setStatus(`loaded “${entry.name}” — ${n} parameter${n === 1 ? "" : "s"}`
              + `${entry.grouping_config_path ? " and a tuned grouping config" : ""}`
              + ", reconstruct to use it");
  }
  onLoaded();
}

export async function savePreset(name, extras = {}) {
  const label = String(name || "").trim();
  if (!label) {
    setStatus("give the parameter set a name first", "error");
    return null;
  }
  const dir = extras.dir || (state.settings.scene_path ? null : presetState.extra[0]);
  if (!dir && !state.settings.scene_path) {
    setStatus("no folder to save into — load a scene, or use “Look in…”", "error");
    return null;
  }
  try {
    const saved = await post("/api/presets/save", {
      dir: dir || null,
      scene: state.settings.scene_path || "",
      name: label,
      settings: state.settings,
      config_path: extras.config_path || state.settings.grouping_config_path || null,
      tuning: extras.tuning || null,
    });
    await refreshPresets();
    setStatus(`saved “${label}” → ${saved.preset.path}`);
    return saved.preset;
  } catch (error) {
    setStatus(error.message, "error");
    return null;
  }
}

async function deletePreset(entry) {
  if (!entry) return;
  if (!window.confirm(`Delete the parameter set “${entry.name}”?\n\n`
                      + `${entry.path}\n\nThe images are not touched.`)) return;
  try {
    await post("/api/presets/delete", { path: entry.path });
    await refreshPresets();
    setStatus(`deleted “${entry.name}”`);
  } catch (error) {
    setStatus(error.message, "error");
  }
}

