# Method

How PLECTA turns a binary mask into overlap-aware filament instances, and what
each stage is and is not allowed to use.

This document is **descriptive**: it carries no measurements. Every number
PLECTA has measured is recorded in [`evidence/`](evidence/) as
machine-readable JSON, indexed by [`evidence/README.md`](evidence/README.md).
Every effective parameter value lives in
[`plecta/parameters.yaml`](plecta/parameters.yaml), which is what the
executable actually reads.

## Contract

PLECTA accepts a 2-D binary foreground or centreline mask and returns a sparse
multilabel stack of filament instances. Pixels at a crossing may belong to more
than one instance.

The evaluated grouping stage uses **mask geometry only**. It does not read the
source image, the ground truth, or a clean reference mask. Everything else in
the repository — depth, width measurement, rendering — runs after the grouping
is fixed and cannot revise which pixels were grouped together.

## Graph construction

The mask is binarized, skeletonized, and pruned of short spurs. Adjacent
junction pixels are merged into nodes, so one crossing is one node rather than
a cluster of them.

Short connectors are resolved before matching, on a three-way distinction the
parameters name: an arm of at most `bridge_px` (5 px) between two crossings is
absorbed outright into the merged crossing; one of at most `join_px` (14 px)
puts its two crossings into one node for matching while remaining a real arm
in its own right; and a free-ended arm of at most `absorb_free_px` (2 px) is
absorbed into the crossing it touches as debris. Dead-end hairs of at most
`spur_px` (3 px) are pruned first. The remaining connected pieces become
ordered **arms**, each with one **stub** at either end. Stubs are the units the
method has to pair up.

Each stub receives an outward tangent and a signed curvature from a polynomial
fit taken in **arclength** rather than pixel count, so a diagonal arm gets the
same support as a horizontal one (the arclength is summed along the pixel
staircase, which is exact at 0° and 45° and reads a straight arm at most 8.2 %
long between them, at 22.5°). The fit window is `window_local` (24 px) on the
first round and `window_chain` (55 px) once arms are chained; the fit is a
straight line, with curvature 0, below `min_quadratic` (18 px) of arclength
and a quadratic above it. A frame is marked reliable only when at least 3
samples span at least 3 px of arclength; unreliable frames are excluded from
the gap candidates.

## Linking

Several coupled rounds alternate two exact matching problems.

**Crossing matching.** At each junction, maximum-weight matching pairs
compatible stubs from different arms. The cost combines direct tangent
reversal, chord-turn geometry, and curvature continuity (formula below).
Leaving a stub unmatched is always allowed, and an edge is eligible only when
its cost falls below the sum of the two stubs' unmatched prices (2 `j_unmatched`
= 1.24 rad for a crossing) — so the matcher declines rather than forcing an
implausible pairing.

**Gap matching.** Among the stubs still free, one global matching bridges gaps
in the mask. Candidates are gated before they are priced: both frames reliable,
different arms, different junctions, and distance (`gap_max_len`, 85 px),
tangent angle (`gap_max_theta`, 0.4 rad) and chord-turn angle (`gap_max_phi`,
0.28 rad) all within bounds. The cost then also charges for gap length, and
eligibility again requires it to clear a ceiling (2 `g_unmatched` = 0.6).

**Link cost.** For two stubs a and b with outward unit tangents t_a, t_b and
tip-to-tip chord of length L (px) and unit direction u, let θ be the angle
between t_a and −t_b, φ_a the angle between t_a and u, φ_b the angle between
t_b and −u, and κ the signed curvatures, all angles in radians. Then

    cost = w_direct · θ
         + w_turn · min(1, L / chord_floor) · (φ_a + φ_b)
         + w_len · L / len_scale
         + w_kappa · kappa_scale · |κ_a + κ_b|

with, as shipped, w_direct 0.6, w_turn 1.2, chord_floor 4 px, w_len 0 and
w_kappa 1.0 at a crossing (`j_*`), and w_direct 0.2, w_turn 1.0, chord_floor
3 px, w_len 0.15, len_scale 60 px and w_kappa 0.5 across a gap (`g_*`);
`kappa_scale` is 30 for both. The implementation is `link_cost` in
[`plecta/geometry.py`](plecta/geometry.py).

Cycles are broken after each matching step only when `break_rings` is on; the
evaluated configuration leaves it off, so a matched ring stands and a closed or
looping strand is one instance.

The rounds are coupled because **every accepted join lengthens a chain, and a
longer chain estimates direction better**. Later rounds therefore refit geometry
over the assembled chains rather than locally, so accumulated context can revise
links that were ambiguous when only a short arm was visible. A fixed annealing
schedule (`anneal_start` 0.85 over `n_rounds` 8) tightens the gates across
rounds and reaches full strictness only in the last one. The solver keeps the
lowest-objective round among those at full strictness, so in the evaluated
configuration it returns that final round rather than selecting among several.

Connected components of accepted arm links define the instances. Each instance
contains its arm pixels and every junction cluster it touches — which is what
makes the output overlap-aware, since a crossing pixel is written into *every*
instance running through it. Isolated one-arm fragments below a minimum length
are omitted. Gap links affect grouping but are not painted into the core
output.

## Configuration

[`plecta/parameters.yaml`](plecta/parameters.yaml) materializes every effective
value across all six sections — `grouping_2d`, `depth_3d`, `joint_greyscale`,
`width_sampling`, `width_profile` and `rendering` — and
[`plecta/parameters.py`](plecta/parameters.py) builds each stage's parameter
object from it.

Nothing in the code carries a tuned value of its own. The dataclass defaults
exist only so the classes are constructible in isolation and are overwritten
from the file on every load; the file is required, and a missing or incomplete
section fails loudly rather than falling back. That is what makes "the YAML is
the configuration" a property rather than an aspiration, and
[`tests/test_parameters.py`](tests/test_parameters.py) enforces it in both
directions.

[`plecta/params.json`](plecta/params.json) is the frozen record of the
`grouping_2d` section alone — that section only, not the whole configuration.
`plecta.parameters.verify_against_frozen()` asserts `parameters.yaml` still
agrees with it and the test suite calls that check, so a stray edit to the
grouping section fails the tests instead of silently invalidating published
results. Its SHA-256 is the provenance anchor for [`evidence/`](evidence/).

## What is measured

The main outcome is **common-fragment pairwise F1**. The metric is
[`plecta/score.py`](plecta/score.py); its module docstring gives the fragment
derivation and the pairwise TP/FP/FN formulae, and is the single description of
them. Cutting both prediction and truth into the same atomic fragments and
scoring agreement about which pairs share an instance makes the score
independent of how either side numbered its instances.

Precision, recall, instance recovery, adjusted Rand index, and the
variation-of-information split and merge components are recorded alongside it.

Development and held-out scene sets are drawn from disjoint seeds, and a third
set is locked and left unevaluated. The split, its seeds and its executable
verifier are described in
[`evidence/README.md`](evidence/README.md#evaluation-split); the aggregate
results are in
[`evidence/benchmark_summary.json`](evidence/benchmark_summary.json) and the
per-scene rows behind them in
[`evidence/heldout_per_scene.json`](evidence/heldout_per_scene.json).

## Scope

The evidence supports 2-D overlap-aware reconstruction on synthetic scenes from
the development generator. Held-out scenes are independent draws from that same
generator, so they measure **sampling robustness, not transfer** to an
independent image distribution.

It does not establish calibrated physical widths or general real-image
performance. Width measurement and ribbon rendering are downstream optional
stages, and default-off silhouette absorption changes grouping and was absent
from the held-out result.

Two limitations of the optional depth stage are worth stating plainly, since
they are not visible in the aggregates:

- The shipped over/under rule was **checked** on a held-out optical set whose
  seeds are disjoint from every tuning set, and the choice of rule, its weight,
  its noise floor and its abstention threshold were all fixed before that set
  existed. **One geometry constant — the evidence core's half-size — was
  selected by a sweep on that same set**, so the default cannot be described as
  pre-frozen. The sweep is flat across the range examined, and the value
  matches what the radius-free fallback already produced, which bounds but does
  not excuse the optimism.
- The stored depth aggregates predate a change to the evidence rule and were
  produced under the previous one. That rule stays selectable and reproduces
  its records exactly, but those figures **need regenerating** before they
  describe the shipped stage.

## Optional stages

These run after grouping is fixed. None of them can change it.

### Depth (2.5-D)

The depth stage finds projected crossings, reads one grayscale channel to
decide which instance lies on top at each, resolves those local calls into one
globally consistent order, infers the fewest layers that order needs, solves a
height per instance under a compact-stack prior, and can sweep circular tubes
to PLY or OBJ. Three idealisations sit in that sentence: the image is a
parallel projection along the beam; the order is the one that satisfies the
most evidence only in components of up to 14 instances, while larger ones are
ordered greedily and can reverse a call that nothing contradicts; and
instances with nothing beneath them share the centre plane z = 0 rather than
resting on one substrate, which thickens the film where their radii differ.

The cue is **occlusion**: at a projected crossing the shared core shows the
upper rod's appearance uninterrupted, while the lower rod's ridge is
interrupted there. That takes the filaments as opaque, and each rod's flank
grey as the grey it shows in the core. The question asked of the image is how
far the core's appearance sits from each rod's own flanks, normalised so that a
crossing whose rods differ by less than the flank noise (the spread of each
rod's flank grey about its own median, which also holds any brightness change
along the rod) cannot report certainty. The shipped rule reads a
**constant-size core**, so no radius enters the evidence path, and builds no
gradient image; the lower rod's flank samples nearest the core then fall inside
the upper rod's stroke wherever r_upper / sin θ, θ the crossing angle, exceeds
the core's half-size.

For crossing rods i and j, let m_c be the median grey of the pooled core
samples (the arcs within `core_px` = 7.5 px of the crossing on either
centreline), m_i and m_j the median grey of each rod's flank samples (arclength
beyond the core, out to a window of max(`window_px` = 22 px, 3 · core)), and σ̂
the noise scale, 1.4826 times the median absolute deviation of the flank greys
about each rod's own median, the two residual sets pooled. The shipped
`noise_floored` score is

    F = (|m_c − m_j| − |m_c − m_i|) / max(|m_i − m_j|, 2 σ̂)
    s = w_intensity · F          (w_intensity = 2.0)

and s > 0 puts rod i on top. The crossing abstains when |s| < `abstain_score`
(0.40) or when either rod has fewer than `min_flank_px` (6) flank samples; the
legacy `abstain_band` (0.15, a probability band) drives only the two legacy
scoring rules. `p_over` in the output is sigmoid(s), a display transform and
not a calibrated probability. Once an order is fixed, heights satisfy
z_hi − z_lo ≥ r_hi + r_lo + `z_gap_px` (0 px as shipped) for every projected
crossing, solved bottom-up for the lowest stack; z and r are in pixels.

Every rule abstains rather than guesses — too few clean flank samples, or a
score inside the abstention band, and the crossing is reported undecided. An
abstained crossing still means the two instances overlap in projection and must
clear each other in z, so `undecided_order` chooses how that tie is broken:
either by graph colouring with precedence, which seeks the fewest levels with
DSATUR (a greedy heuristic, since colouring is NP-hard, so the fewest is not
guaranteed), or by the historical id-rank order. Both arrangements are solved
and the thinner film is kept.

Radii no longer take part in the evidence, but they still decide which pairs
graze, set the clearance r_i + r_j every stacked pair must satisfy, and become
the exported tube's radius. That clearance is exact for two horizontal axes
that cross; a grazing pair whose axes pass a distance d apart in projection
needs only √((r_i + r_j)² − d²), so clearing it with r_i + r_j over-separates
it.

`DepthParams` is the complete list of what the stage may use. The fields, their
defaults, and the measurements behind each choice — including the alternative
scoring rules kept for reproducibility, the grazing-evidence option, and a
known limitation of the global ordering pass — are documented in the field
comments of [`plecta/parameters.yaml`](plecta/parameters.yaml) and in
`plecta/depth.py`. `solver_report` records the evidence
rule, sampling geometry and abstention threshold a run actually used, so a
stored record describes itself rather than depending on the `parameters.yaml`
of the day.

Heights that let a filament bend along its length, rather than one per
instance, are not part of PLECTA: that height model is PLECTA-DEM's, which
builds on this package.

### Greyscale characterization

[`plecta/image/`](plecta/image/) measures each instance against a registered
greyscale image — width, brightness, and how much to trust either number — and
can re-render instances as smooth ribbons. Image intensity never affects
grouping. Nothing in the stage is specific to a modality; it was developed and
validated on SEM, and the scene loader's default filename is `sem.png`. See
[`plecta/image/README.md`](plecta/image/README.md).

### Joint mode

`joint_greyscale` configures a mechanism the pipeline does not run: letting a
registered greyscale image influence the 2-D junction matching at the pairs
geometry finds ambiguous. It was built, measured, and **rejected**, and is kept
only as the record of that finding. Nothing imports it, there is no console
script, and the only way to run it is `python -m plecta.joint`. **No 2-D
improvement is claimed for it anywhere.**

## Where the rest is

| If you want | Read |
|:--|:--|
| Machine-readable aggregates and provenance | [`evidence/`](evidence/) |
| How the evaluation split was drawn | [`evidence/README.md`](evidence/README.md#evaluation-split) |
| Every tunable of every stage | [`plecta/parameters.yaml`](plecta/parameters.yaml) |
| Source modules and architecture | [`plecta/README.md`](plecta/README.md) |
