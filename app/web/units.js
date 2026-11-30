/** How a pixel length is written down. Display only.
 *
 * The geometry is solved in pixels and nothing here can reach it -- this
 * mirrors `plecta_app/units.py` on the presentation side, and exists as its own
 * module because the panel and the scale bar both need it and used to carry a
 * copy each.
 */

const NM_PER = { px: 1, nm: 1, um: 1000 };
const UNIT_LABEL = { px: "px", nm: "nm", um: "µm" };

/** Display units per pixel, and which unit that is. `px` when no scale is set. */
export function perPixel(scale) {
  const unit = scale?.unit || "px";
  if (unit === "px" || !scale?.nm_per_px) return { factor: 1, unit: "px" };
  return { factor: scale.nm_per_px / NM_PER[unit], unit };
}

export function inUnit(px, scale) {
  const { factor, unit } = perPixel(scale);
  return { value: px * factor, unit };
}

export const unitLabel = (unit) => UNIT_LABEL[unit] || unit;

/** Precision follows magnitude: "0.1 µm" throws away what "134.9 px" said. */
export function formatLength(px, scale) {
  const { value, unit } = inUnit(px, scale);
  const magnitude = Math.abs(value);
  const digits = magnitude >= 100 ? 0 : magnitude >= 10 ? 1 : magnitude >= 1 ? 2 : 4;
  return `${value.toFixed(digits)} ${unitLabel(unit)}`;
}
