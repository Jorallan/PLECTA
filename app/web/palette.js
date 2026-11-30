/** One colour vocabulary for both views, so a filament looks the same in each,
 *  and the one rule both use to decide what a pick lights up. */

const INSTANCE = [
  [77, 212, 192], [167, 139, 250], [251, 146, 60], [96, 165, 250],
  [244, 114, 182], [163, 230, 53], [250, 204, 21], [34, 211, 238],
  [248, 113, 113], [129, 140, 248], [45, 212, 191], [217, 119, 6],
];

/** Bottom (cool) to top (warm): layer and height read the same way.
 *
 *  Monotone in luminance, which the previous ramp was not. That one ran up to
 *  a bright yellow in the middle and back down to a dark red at the top, so
 *  the BOTTOM and the TOP of the stack came out only 1.84:1 apart in contrast
 *  -- the two extremes of a ten-level film looked equally bright, and under
 *  deuteranopia the whole middle collapsed. This one rises the whole way:
 *  5.5x from end to end, 5.7x simulated deuteranopic, and monotone in
 *  both, so "higher is brighter" holds however the reader sees colour.
 *  Worst step against the #0d0e0f canvas is 3.0:1. */
const DEPTH = [
  [62, 92, 162], [56, 126, 188], [64, 160, 190], [88, 190, 168],
  [142, 210, 134], [198, 216, 104], [242, 208, 96], [255, 238, 158],
];

/** The two rods of one crossing, told apart. The same pair colours the numbers
 *  in the inspector and the rods themselves, so "rod 100 is on top of rod 150"
 *  can be read off the picture instead of counted out. Chosen to clash with
 *  nothing already meaningful here: gold is the picked crossing, violet its
 *  relations, amber abstention, red a flip. */
const PAIR = [[86, 214, 255], [255, 122, 205]];

/** How a crossing relates to the picked one: "picked", "related" (the same
 *  contradiction group, or a shared filament) or "". Lives here, with the
 *  colours it selects, because both views have to answer it the same way --
 *  they used to answer it in two identical copies. */
export function focusOf(crossing, focus) {
  if (!focus) return "";
  if (crossing.i === focus.i && crossing.j === focus.j
      && crossing.x === focus.x && crossing.y === focus.y) return "picked";
  if (focus.cycle !== null && focus.cycle !== undefined
      && crossing.cycle === focus.cycle) return "related";
  if (crossing.i === focus.i || crossing.j === focus.i
      || crossing.i === focus.j || crossing.j === focus.j) return "related";
  return "";
}

/** Which of the pair an instance takes in a crossing, or null if neither. */
export function pairColour(crossing, id) {
  if (!crossing) return null;
  if (id === crossing.i) return PAIR[0];
  if (id === crossing.j) return PAIR[1];
  return null;
}

export const pairA = () => PAIR[0];
export const pairB = () => PAIR[1];

const lerp = (a, b, t) => a + (b - a) * t;

export function instanceColour(id) {
  return INSTANCE[(Math.abs(Number(id)) * 7 + Math.floor(Math.abs(Number(id)) / 10)) % INSTANCE.length];
}

/** Continuous ramp over the depth palette; `t` is clamped to [0, 1]. */
export function depthColour(t) {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  const scaled = clamped * (DEPTH.length - 1);
  const low = Math.floor(scaled);
  const high = Math.min(DEPTH.length - 1, low + 1);
  const frac = scaled - low;
  return [
    lerp(DEPTH[low][0], DEPTH[high][0], frac),
    lerp(DEPTH[low][1], DEPTH[high][1], frac),
    lerp(DEPTH[low][2], DEPTH[high][2], frac),
  ];
}

/** Colour modes an extension adds: name -> (record, extent) => [r, g, b], the
 *  name being the value of the <option> it appends to the colour select. Both
 *  views ask here before the built-in modes. */
export const colourModes = new Map();

export function colourFor(record, mode, extent) {
  const added = colourModes.get(mode);
  if (added) return added(record, extent);
  if (mode === "grey") {
    // one material, faintly varied per instance so touching tubes still read
    // as separate objects under the same lighting
    const jitter = ((Math.abs(Number(record.id)) * 37) % 13) - 6;
    const level = 214 + jitter;
    return [level, level, level];
  }
  if (mode === "instance") return instanceColour(record.id);
  if (mode === "z") {
    const span = extent.zMax - extent.zMin || 1;
    return depthColour((record.z - extent.zMin) / span);
  }
  if (mode === "layer") {
    // PLECTA's K: the layering the DECIDED over/under relations force
    return depthColour(record.layer / Math.max(1, extent.layerMax));
  }
  // default: the stack level metric z actually realises (see depth.stack_levels)
  return depthColour(record.level / Math.max(1, extent.levelMax));
}

export const css = (rgb, alpha = 1) =>
  `rgba(${Math.round(rgb[0])}, ${Math.round(rgb[1])}, ${Math.round(rgb[2])}, ${alpha})`;
