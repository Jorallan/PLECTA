# Code guide

A map of the source for someone reading it for the first time. For what the
method does and why, read [`METHOD.md`](METHOD.md); for how to run it, the
[`README.md`](README.md). Line numbers refer to the files as of version 0.1.1
and will drift; the function names will not.

## Data flow

```
mask image (.png, filament pixels > 0)
  graph.read_mask                      binary array
  graph.build_graph                    skeletonize, prune spurs, cut at junctions
                                       -> SkelGraph (arms, stubs, nodes)
  linking.solve                        rounds of: build_frames (geometry.fit_frame)
                                       -> resolve_junctions -> bridge_gaps
                                       -> Matching {stub: stub}, chains [[arm ids]]
  predict.instances_from_chains        paint each chain, crossing pixels shared
  predict.save_multilabel_npz          pred_multilabel.npz  (shape, ids, indptr, indices)
```

The optional stages start from the same `predict(..., return_internals=True)`
result (instances, graph, matching, chains) and never feed back into it:

```
chains --depth.centrelines_from_chains--> centrelines {id: (K,2) x,y}
greyscale image --image.measurement.load_sem--> SemImage (background field, noise)
  image.measurement.measure_diameters -> FWHM width per instance -> radii
  depth.run_scene: identify_crossings -> crossing_evidence (over/under score)
     -> resolve_global_order -> compact_order / assign_layers
     -> solve_metric_z (heights) -> pred_depth.json, tube meshes (PLY/OBJ)
  image.pipeline.measure_scene: cuts -> bundles.aggregate -> width, brightness
     -> image.refine.refine_scene (optional ribbons) -> CSV, JSON, figures
```

Every tunable comes from `plecta/parameters.yaml` through
`plecta/parameters.py`; the dataclass defaults in the code are not the shipped
values.

## `plecta/` package

### Grouping (mask in, instances out)

| File | Contents (line numbers) |
|:--|:--|
| `graph.py` | `read_mask` (41), `degree_map` (54), `prune_spurs` (62), `Arm` (169), `Stub` (179), `Node` (190), `SkelGraph` (198), `build_graph` (232): skeleton to arms/stubs/nodes, merging crossings joined by short connectors (`bridge_px`, `join_px`, `absorb_free_px`). |
| `geometry.py` | `Frame` (26), `arclength` (35), `fit_frame` (74): outward tangent and curvature of a stub, fitted in arclength; `LinkCost` (138), `link_cost` (147): the join cost (formula in METHOD.md). Also the shared helpers `_densify` and `_unit_normals`. |
| `linking.py` | `Params` (32), `walk_from_stub` (100), `build_frames` (134), `resolve_junctions` (272), `bridge_gaps` (299), `matching_objective` (327), `break_cycles` (380), `chains_from_matching` (421), `solve` (434). The two matchings use networkx maximum-weight matching (`_max_weight_pairs`, 148); gap candidates come from a scipy kd-tree (`_gap_candidates`, 206). |
| `predict.py` | `load_params` (33), `instances_from_chains` (62), `predict` (103; typing overloads precede it at 89 and 96), `save_multilabel_npz` (121), `find_scenes` (138), `main` (146): the `plecta` command. |
| `__init__.py` | Re-exports `Params`, `load_params`, `predict`, `save_multilabel_npz`: the stable public surface (see `tests/test_core_contract.py`). |

### Configuration

| File | Contents |
|:--|:--|
| `parameters.yaml` | Every tunable of every stage, in six sections: `grouping_2d`, `depth_3d`, `joint_greyscale`, `width_sampling`, `width_profile`, `rendering`. |
| `parameters.py` | `flatten` (60), `build` (85): fill a dataclass from its section and apply `KEY=VALUE` overrides, refusing missing or unknown keys; `verify_against_frozen` (136): asserts `grouping_2d` equals `params.json`. |
| `params.json` | Frozen record of `grouping_2d`; never edited (its SHA-256 anchors `evidence/`). |

### Scoring and tuning

| File | Contents |
|:--|:--|
| `score.py` | `common_fragments` (93), `assign_fragments` (134), `pairwise_scores` (209), `score` (271): the common-fragment pairwise metric. |
| `tune.py` | `TuneConfig` (102), `Scene` (118), `discover_scene` (235), `tile_scene` (262), `tune` (297), `write_config` (446), `load_config` (474), `apply_config` (488), `main` (501): the `plecta-tune` command. A tuned file is separate from `params.json`; `plecta --params` applies it. |

### Depth stage (`depth.py`, optional)

`DepthParams` (119), `PredCrossing` (266); crossings: `identify_crossings`
(302), `identify_contacts` (356, grazing pairs), `clearance_violations` (424);
evidence: `crossing_evidence` (660), `flank_noise_sigma` (550),
`noise_floored_feature` (577), `combine_channels` (604), `decision_threshold`
(519); ordering: `resolve_global_order` (920, with `_exact_order` for
components up to `exact_max_nodes`, otherwise `_greedy_order`),
`compact_order` (1111, DSATUR colouring of abstained pairs), `assign_layers`
(1363); heights: `solve_metric_z` (1385); driver: `run_scene` (1457);
output: `write_pred_depth` (1686), `tube_mesh` (1705), `scene_tubes` (1747),
`export_ply` (1763), `export_obj` (1799); `centrelines_from_chains` (1819);
`main` (1852): `python -m plecta.depth`.

### Greyscale stage (`image/`, optional)

| File | Contents |
|:--|:--|
| `measurement.py` | `SemImage` (53), `read_gray` (68), `background_field` (95), `load_sem` (130), `CutParams` (139), `measure_cut` (235): one perpendicular FWHM cut; `measure_diameters` (308), `width_to_diameter` (383): the widths the depth stage uses as radii. |
| `bundles.py` | `SampleParams` (60), `Bundle` (88), `order_chain` (149), `chain_points` (190), `collect_cuts` (413), `aggregate` (477), `node_distance` (551): where to cut, and one width per instance with a block-bootstrap interval. |
| `pipeline.py` | `SceneResult` (28), `measure_scene` (49): the library entry point. |
| `refine.py` | `RefineParams` (22), `smooth_polyline` (58), `render_ribbon` (104), `absorb_overlapping` (152), `refine_scene` (221): optional ribbons. |
| `overlay.py` | `overlay_figure` (32), `width_table_figure` (125): the figures (need matplotlib). |
| `predict.py` | `main` (24): the `plecta-image` command. |

### Rejected experiment

`joint.py`: `JointParams` (78), `resolve_junctions_joint` (217), `solve_joint`
(287), `predict_joint` (346; overloads at 330 and 338), `main` (372). Greyscale appearance inside the
junction matching, kept as a record of a negative result; nothing imports it
and it is run only as `python -m plecta.joint`.

## `app/` (optional browser app, not packaged)

`app/run.py` starts a local HTTP server (`plecta_app/server.py`) over a cached
pipeline (`pipeline.py`) that calls `plecta.depth` and `plecta.image` through
the adapter `depth.py`. `scene.py` reads the input formats, `centerlines.py`
thins raster inputs, `settings.py` defines every parameter (the UI is
generated from it), `render_sem.py` re-renders the film as an SEM-like image,
`presets.py` and `grouping_tune.py` save parameter sets and run `plecta-tune`
as a background job. The front end is plain ES modules in `app/web/`. See
[`app/README.md`](app/README.md).

## `tools/` and `tests/`

`tools/make_parameters_yaml.py` prints a `parameters.yaml` scaffold from the
dataclasses and `params.json`; diff it against the maintained file, do not
overwrite. `tests/` covers the public contract, the parameter file, the frozen
configuration and its lineage, the scoring metric, the seed manifest, the
depth stage and the width measurement; `app/tests/` covers the app. Tests that
need evaluation scenes skip when `.local/evaluation/data/` or the
`PLECTA_REAL_SCENE`, `PLECTA_SYNTH_ROOT` and `PLECTA_APP_SCENE` variables
point nowhere.

## Command-line entry points

| Command | Defined at | Module |
|:--|:--|:--|
| `plecta` | `pyproject.toml` `[project.scripts]` | `plecta.predict:main` |
| `plecta-image` | same | `plecta.image.predict:main` |
| `plecta-tune` | same | `plecta.tune:main` |
| `python -m plecta.depth` | none (module only) | `plecta.depth:main` |
| `python -m plecta.joint` | none (module only) | `plecta.joint:main` |
