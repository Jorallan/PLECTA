"""Descriptions of everything the app reports, for the generated reference.

The settings already describe themselves in `settings.CATALOG`; this is the
other half — what each number in a result MEANS, and which of the fixed
constants are deliberately not parameters. Kept next to the code rather than in
the document, so a generated reference cannot drift from what the pipeline
actually emits (`tests/test_reference.py` enforces both).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

# ── what a result reports ─────────────────────────────────────────────────

REPORT_FIELDS: List[Tuple[str, str, str]] = [
    ("n_instances", "counts",
     "Filaments in the scene. From the annotation, or from thinning each page "
     "of a raster input, or from PLECTA's grouping of a mask."),
    ("n_crossings", "counts",
     "Projected centreline intersections between two different filaments. "
     "Several segment hits along one shallow contact are merged into one "
     "crossing (see `crossing_merge_px`)."),
    ("n_decided", "evidence",
     "Crossings where the image evidence produced a call: the signed evidence "
     "score satisfies |s| >= the abstention threshold (0.40 by default, in "
     "score units). This is about evidence only — a decided crossing may still "
     "be overruled later."),
    ("n_abstained", "evidence",
     "Crossings the evidence could not call: |s| below the threshold, or too "
     "few clean flank samples, or no image at all. They are still separated in "
     "z; they simply claim no side."),
    ("n_relations_flipped", "evidence",
     "Decided crossings whose local call the single consistent order could NOT "
     "satisfy, so it was reversed. Resolving a contradiction requires "
     "reversing at least one relation in it, and the solver maximises the "
     "total satisfied score (exactly in components of up to 14 instances; "
     "greedily above). Note a measured defect recorded in PLECTA: above 14 "
     "instances the order is greedy and can also reverse relations that lie "
     "on no contradiction cycle, which an exact order never does (on the "
     "reference all 41 such flips lie in its one 205-instance component). "
     "The raw local score is kept either way, so the original reading is "
     "always visible."),
    ("n_precedence_cycles_raw", "evidence",
     "Groups of filaments whose RAW local calls cannot all be true at once — "
     "A over B, B over C, C over A — counted before the global order corrects "
     "anything. 'Above' has to be one consistent ordering, whichever height "
     "model places the filaments afterwards. Cycles are expected from noisy "
     "evidence; they are counted rather than hidden, and `crossings[].cycle` "
     "says which group a crossing belongs to."),
    ("n_components", "structure",
     "Connected components of the graph of DECIDED relations. Filaments in "
     "different components have no evidence tying them together, so their "
     "relative height is a tie-break."),
    ("n_components_exact", "structure",
     "How many of those components were small enough (<= 14 instances) for the "
     "exact maximum-weight ordering rather than the greedy one."),
    ("n_grazing_overlaps", "geometry",
     "Pairs whose STROKES overlap in projection without their centrelines "
     "crossing — abutting ends, side-by-side runs, shallow grazes. The app "
     "always enters them as abstained: clearance, no opinion. (PLECTA can "
     "optionally read the image at the point of closest approach instead — "
     "`grazing_evidence` — and that option is not exposed here.)"),
    ("grazing_constrained", "geometry",
     "Whether those pairs were required to clear each other. False is "
     "PLECTA's own constraint set (crossings only) and leaves them free to "
     "interpenetrate."),
    ("n_layers", "depth",
     "K: the fewest layers the DECIDED over/unders force, i.e. the longest "
     "chain in the corrected relation graph. With no image evidence nothing is "
     "decided and K is 1 — which says the evidence forces one layer, NOT that "
     "the film is flat."),
    ("n_stack_levels", "depth",
     "The depth the solved film actually has: the longest chain over every "
     "constraint, decided and abstained alike. Always at least K, and the "
     "number the viewer slices and colours by."),
    ("film_thickness_px", "depth",
     "Top surface of the highest filament to the bottom surface of the lowest, "
     "in pixels. Shown in the chosen unit when a pixel size is known."),
    ("metric_z_status", "depth",
     "How the heights were obtained. `compact_stack` is one bottom-up sweep — "
     "the lowest point of the feasible set (with the bottom filaments' "
     "centrelines on z = 0, not resting on a substrate: 123.5 px against "
     "119.4 px resting, on the reference); `no_edges` means nothing "
     "overlapped at all. A height model an extension adds reports its own "
     "status here."),
    ("ordering", "depth",
     "Which over/under solver ran: `hybrid`, which re-orders a whole connected "
     "component, greedily above 14 instances, and so can reverse a relation "
     "nothing contradicts, or `exact`, "
     "which reverses only relations on a genuine contradiction cycle."),
    ("undecided_order", "depth",
     "Which rule was asked for when stacking pairs the evidence could not "
     "decide: `compact` or `id_based`."),
    ("undecided_placement", "depth",
     "Which arrangement was actually used. `compact` costs both and keeps the "
     "thinner film, so this reads `coloured` or `id_rank` and tells you which "
     "one won."),
    ("clearance_violations", "gate",
     "Pairs whose SOLVED tubes still pass through each other: their height "
     "difference is less than r_i + r_j + gap. Exact for crossings; for a "
     "grazing pair, whose axes pass d apart, an upper bound (they meet only "
     "below sqrt((r_i + r_j)² - d²)): 189 counted, 170 in 3-D on the "
     "reference. Measured on the output, over "
     "BOTH crossings and grazing pairs whatever was constrained, and reported "
     "rather than repaired. Non-zero is expected while grazing overlaps are "
     "left free; it should be empty once they are cleared."),
    ("image_evidence", "provenance",
     "Whether over/under came from the image at all. False means every "
     "crossing abstained and the vertical order is a deterministic tie-break "
     "on instance id, not a measurement."),
    ("scoring", "provenance",
     "Which of PLECTA's evidence rules produced the scores. `noise_floored` is "
     "the shipped one: a single intensity channel, s = 2 * F_inf, normalised "
     "by the larger of the two rods' own contrast and twice the within-rod "
     "flank noise. The other two are the superseded log-odds-shaped rules, "
     "retained for reproducing stored records."),
    ("abstain_threshold", "provenance",
     "The |s| a crossing had to reach to be decided, in score units, as this "
     "run applied it. Under `noise_floored` it is `abstain_score` directly; "
     "under the two legacy rules it is `abstain_band` converted exactly to "
     "score units (0.15 -> 0.6190). Stamped here so a stored run says what it "
     "decided at rather than depending on the defaults of the day."),
    ("core_mode", "provenance",
     "How the crossing core was sized. `flat` is shipped: a constant, with no "
     "radius entering the evidence path at all. `radius_scaled` is the "
     "historical `max(core_px, 1.1*(r_i+r_j)/2 + 2)`, retained for "
     "reproduction."),
    ("core_px", "provenance",
     "The core half-size in pixels: the constant itself under `flat`, the "
     "floor of the radius-scaled expression under `radius_scaled`."),
    ("timings_s", "provenance",
     "Seconds per stage. Stages are cached on exactly what changes them, so "
     "moving a threshold re-runs the decision, not the measurement."),
    ("physics", "provenance",
     "Which copy of the depth physics ran. The app does not implement it: "
     "crossings, evidence, ordering, layers and heights all come from the "
     "PLECTA package, so this is the path that was imported."),
    ("notes", "provenance",
     "Anything the loader had to decide or could not do: pages too small to "
     "thin, a guessed pixel size, a grayscale refused for the wrong size."),
]

# ── constants that are deliberately NOT parameters ────────────────────────

FIXED_CONSTANTS: List[Tuple[str, str, str]] = [
    ("w_intensity", "2.0",
     "The single channel weight: the score IS w_intensity * F_inf, so this "
     "sets the units `abstain_score` is measured in. Pinned at 2 by "
     "measurement on the clean held-out set, not a preference — moving it "
     "would move the meaning of the threshold with it."),
    ("w_sharpness", "1.0",
     "Read only by the two legacy scoring rules; the shipped rule has no "
     "sharpness channel. It was dropped on measurement: the channel decided "
     "0.2% of real crossings, agreed with the intensity channel at chance "
     "(kappa ~ +0.09), scored 0.54-0.59 standalone, and changed zero "
     "directions across 2649 crossings. The old logistic pair was "
     "(2.446, 1.576)."),
    ("window_px / core_px", "22 px window floor / 7.5 px flat core",
     "The evidence sampling geometry. The core is a CONSTANT 7.5 px "
     "(core_mode=\"flat\") and reads no radius at all; window = "
     "max(22, 3*core) follows it. 7.5 px matched the oracle per-rod core's "
     "decision rate (88.0% vs 87.5%) on the clean held-out set. "
     "core_mode=\"radius_scaled\" retains the historical "
     "max(core_px, 1.1*(r_i+r_j)/2 + 2) for reproducing stored records, which "
     "also needs core_px = 6.0. Exposing either would let the UI contradict "
     "the geometry it samples."),
    ("min_flank_px", "6",
     "Fewer clean flank samples than this and the crossing abstains for want "
     "of support rather than being measured badly."),
    ("centreline densify step", "2 px",
     "Internal discretisation of the exact segment-intersection test, applied "
     "inside PLECTA rather than exposed."),
    ("exact_max_nodes", "14",
     "Components up to this size get the exact maximum-weight ordering; larger "
     "ones get greedy insertion with adjacent-swap improvement (on the "
     "reference one component holds 205 of the 307 instances, so most of "
     "the scene is ordered greedily)."),
]

# ── the re-render's own knobs ─────────────────────────────────────────────

RENDER_FIELDS: Dict[str, str] = {
    "supersample": "Render at this factor and box-average down. Presentation, "
                   "not fit — a tuner hands it back untouched.",
    "focus_depth": "Where the focal plane sits: 0 at the bottom of the film, "
                   "1 at the top.",
    "defocus": "Blur sigma in pixels per 10 px away from the focal plane.",
    "shadow_depth": "Depth-darkening length, as a fraction of the film "
                    "thickness: how fast a buried filament loses signal.",
    "detector_bias": "Side-lit component, for a detector mounted off to one "
                     "side. 0 is pure topographic contrast.",
    "noise": "Additive Gaussian sigma on the final image. Fixed seed, so a "
             "figure is reproducible.",
    "background": "Substrate level where nothing was drawn.",
    "yield_exponent": "Exponent on the 1/cos(theta) secondary-electron yield (the flat-surface secant law; tuned to 0.4 on the reference)",
    "match_input": "Match the render's mean and spread to the input image, so "
                   "the two panels are comparable without reshaping the "
                   "render's histogram.",
}
