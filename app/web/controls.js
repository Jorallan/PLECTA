/** The parameter panel, generated from the server's CATALOG.
 *
 * The catalog is the single source for what a parameter is called, what it
 * accepts and what it means, so a new parameter costs one edit in settings.py
 * and none here. This module owns the panel and nothing else: it reports that
 * something settled through the two callbacks `build` is given, and lets the
 * app decide what that is worth.
 */
import { $, state, setStatus, post } from "./core.js";

// supplied by the app at boot: a path was chosen, or a value was changed
let onPath = async () => {};
let onSetting = () => {};

export function build(handlers) {
  onPath = handlers.onPath;
  onSetting = handlers.onSetting;
  buildControls();
}

function buildControls() {
  const host = $("#parameter-groups");
  host.innerHTML = "";
  const groups = new Map();
  for (const entry of state.catalog) {
    if (!groups.has(entry.group)) groups.set(entry.group, []);
    groups.get(entry.group).push(entry);
  }
  for (const [group, entries] of groups) {
    const section = document.createElement("section");
    section.className = "block";
    section.dataset.group = group;
    section.innerHTML = `<h2><span class="chevron">\u25bc</span>${group}`
      + `<span class="count">${entries.length}</span></h2>`;
    const body = document.createElement("div");
    body.className = "block-body";
    for (const entry of entries) {
      if (!entry.advanced) body.appendChild(buildField(entry));
    }
    // Parameters marked advanced are real but rarely set, and at the top of a
    // 312 px sidebar the two optional Scene paths were taking as much room as
    // the four that get used. <details> rather than a hand-rolled disclosure:
    // it is keyboard operable and announced without any code.
    const rare = entries.filter((entry) => entry.advanced);
    if (rare.length) {
      const fold = document.createElement("details");
      fold.className = "advanced";
      const summary = document.createElement("summary");
      summary.textContent = `${rare.length} optional`;
      fold.appendChild(summary);
      for (const entry of rare) fold.appendChild(buildField(entry));
      body.appendChild(fold);
    }
    section.appendChild(body);
    wireCollapse(section);
    host.appendChild(section);
  }
  restoreCollapse();
  applyVisibility();
}

function buildField(entry) {
  const field = document.createElement("div");
  field.className = "field";
  field.dataset.name = entry.name;
  const value = state.settings[entry.name];

  if (entry.kind === "path") {
    const buttons = (entry.pickers || []).map(([kind, label]) =>
      `<button data-pick="${kind}">${label}</button>`).join("");
    field.innerHTML = `<label for="p-${entry.name}">${entry.label}</label>
      <input type="text" id="p-${entry.name}" spellcheck="false">
      <div class="row">${buttons}</div>
      <div class="help">${entry.help}</div>`;
    const input = field.querySelector("input");
    input.value = value || "";
    const commit = async (path) => {
      state.settings[entry.name] = path;
      input.value = path;
      await onPath();
    };
    input.addEventListener("change", () => commit(input.value.trim()));
    for (const button of field.querySelectorAll("button[data-pick]")) {
      button.addEventListener("click", async () => {
        // the dialog is native and modal on the server side; block the button
        // rather than let a second one be opened behind the first
        button.disabled = true;
        try {
          const picked = await post("/api/pick", {
            kind: button.dataset.pick, start: input.value || state.settings.scene_path,
          });
          if (picked.path) await commit(picked.path);
        } catch (error) {
          setStatus(error.message, "error");
        } finally {
          button.disabled = false;
        }
      });
    }
    return field;
  }

  if (entry.kind === "toggle") {
    field.innerHTML = `<div class="toggle"><input type="checkbox" id="p-${entry.name}">
      <label for="p-${entry.name}">${entry.label}</label></div>
      <div class="help">${entry.help}</div>`;
    const input = field.querySelector("input");
    input.checked = Boolean(value);
    input.addEventListener("change", () => {
      state.settings[entry.name] = input.checked;
      applyVisibility();
      onSetting();
    });
    return field;
  }

  if (entry.kind === "choice") {
    const options = entry.choices.map(([key, label]) =>
      `<option value="${key}">${label}</option>`).join("");
    field.innerHTML = `<label for="p-${entry.name}">${entry.label}</label>
      <select id="p-${entry.name}">${options}</select>
      <div class="help">${entry.help}</div>`;
    const select = field.querySelector("select");
    select.value = value;
    select.addEventListener("change", () => {
      state.settings[entry.name] = select.value;
      applyVisibility();
      onSetting();
    });
    return field;
  }

  // number: slider and box are two views of one value (the user's preference)
  field.innerHTML = `<label for="p-${entry.name}">${entry.label}</label>
    <div class="numeric">
      <input type="range" id="p-${entry.name}" min="${entry.min}" max="${entry.max}" step="${entry.step}">
      <input type="number" min="${entry.min}" max="${entry.max}" step="${entry.step}">
    </div>
    <div class="help">${entry.help}</div>`;
  const [slider, box] = field.querySelectorAll("input");
  slider.value = value;
  box.value = value;
  const commit = (source, mirror) => {
    const number = Number(source.value);
    if (!Number.isFinite(number)) return;
    const clamped = Math.min(entry.max, Math.max(entry.min, number));
    state.settings[entry.name] = clamped;
    mirror.value = clamped;
    if (source !== box) box.value = clamped;
  };
  // live while dragging, but only re-run when the slider is let go
  slider.addEventListener("input", () => commit(slider, box));
  slider.addEventListener("change", () => onSetting());
  box.addEventListener("change", () => { commit(box, slider); onSetting(); });
  return field;
}

/** Make a panel's heading fold it. Used by both the catalog-generated panels
 *  and the ones written directly into index.html, so a panel does not lose the
 *  ability to fold just because it was not generated from CATALOG. Idempotent:
 *  a section is only wired once however many times this is called. */
export function wireCollapse(section) {
  if (!section || section.dataset.collapseWired) return;
  const heading = section.querySelector("h2");
  if (!heading) return;
  section.dataset.collapseWired = "1";
  // An <h2> that takes a click is invisible to the keyboard and to a screen
  // reader unless it says what it is. Folding a panel is the main way this
  // sidebar is kept short, so it cannot be mouse-only.
  heading.tabIndex = 0;
  heading.setAttribute("role", "button");
  fold(section, section.classList.contains("collapsed"));
  const toggle = () => {
    fold(section, !section.classList.contains("collapsed"));
    rememberCollapse();
  };
  heading.addEventListener("click", toggle);
  heading.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();               // Space would scroll the panel
    toggle();
  });
}

/** Fold or unfold one panel, keeping what is announced in step with what is
 *  drawn. Every path that changes the state goes through here. */
function fold(section, folded) {
  section.classList.toggle("collapsed", folded);
  const heading = section.querySelector("h2");
  if (heading) heading.setAttribute("aria-expanded", String(!folded));
}

/* Which panels are folded away is a per-user habit, so it outlives a reload. */
const COLLAPSE_KEY = "plecta-app.collapsed";

function rememberCollapse() {
  const folded = [...document.querySelectorAll("section.block.collapsed")]
    .map((section) => section.dataset.group)
    .filter(Boolean);
  try {
    localStorage.setItem(COLLAPSE_KEY, JSON.stringify(folded));
  } catch (error) { /* private mode: the panels just do not persist */ }
}

export function restoreCollapse() {
  let folded = [];
  try {
    folded = JSON.parse(localStorage.getItem(COLLAPSE_KEY) || "[]");
  } catch (error) { return; }
  for (const section of document.querySelectorAll("section.block[data-group]")) {
    fold(section, folded.includes(section.dataset.group));
  }
}

/** `visible_when` hides parameters that the current mode makes meaningless,
 *  which is the only reason a control ever disappears. */
export function applyVisibility() {
  for (const entry of state.catalog) {
    const field = document.querySelector(`.field[data-name="${entry.name}"]`);
    if (!field || !entry.visible_when) continue;
    const shown = Object.entries(entry.visible_when)
      .every(([key, want]) => state.settings[key] === want);
    field.classList.toggle("hidden", !shown);
  }
}

/** Push settings back into the controls after something else moved them. The
 *  controls read their value once, at build time, so a set that changed the
 *  numbers without this would be invisible until the next reload. */
export function reflectSettings() {
  for (const entry of state.catalog) {
    const field = document.querySelector(`.field[data-name="${entry.name}"]`);
    if (!field) continue;
    const value = state.settings[entry.name];
    if (entry.kind === "toggle") field.querySelector("input").checked = Boolean(value);
    else if (entry.kind === "choice") field.querySelector("select").value = value;
    else for (const input of field.querySelectorAll("input")) input.value = value ?? "";
  }
}

