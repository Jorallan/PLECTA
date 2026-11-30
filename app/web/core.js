/** The things every other module needs: the page, the state, and the API.
 *
 * `state` is one mutable object rather than a store, because there is one page
 * and one reconstruction at a time and nothing here is worth a framework. What
 * the server owns -- the catalog, the scene, the result -- is held here as
 * received and never second-guessed.
 */
import { formatLength as writeLength } from "./units.js";

export const $ = (selector) => document.querySelector(selector);

export const state = { catalog: [], settings: {}, scene: null, result: null,
                busy: false, semUrl: null, tunedParams: null,
                untunedMetrics: null, autoTimer: null,
                pick: null, instance: null, pinned: false };

/** Pixels are what the app solves in; the unit is presentation only. */
export const formatLength = (px) => writeLength(px, state.result?.scale);

export function setStatus(text, kind = "") {
  const node = $("#status");
  node.textContent = text;
  node.className = kind;
}

/** Show that the server is working, next to the button that started it.
 *
 * The status line is in the opposite corner from Reconstruct, and the longest
 * jobs here run for seconds -- a mask grouped in 4.5 s, an appearance fit in
 * 12.6 s -- which with a greyed-out button and one word in the far corner
 * reads as a hang. Nested calls are counted so the first one to finish does
 * not clear a bar the second still needs.
 */
let working = 0;
export function setBusy(on) {
  working = Math.max(0, working + (on ? 1 : -1));
  $(".run-bar").classList.toggle("busy", working > 0);
}

export async function api(path, options) {
  const response = await fetch(path, options);
  const payload = response.headers.get("Content-Type")?.includes("json")
    ? await response.json() : null;
  if (!response.ok) throw new Error(payload?.error || `${response.status} ${response.statusText}`);
  return payload;
}

export const post = (path, body) => api(path, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

