# locvalid / native-layout campaign evidence

This directory keeps only curated text evidence. Binary dumps, rejected plugin
variants, local rollback copies, and regenerable board outputs are ignored.

Key artifacts:

- `locvalid_module.log`: three-geometry dense/locvalid bitwise A/B.
- `locvalid_ab/timing.log`: same-engine production `.so` A/B (22.90 → 22.27ms).
- `locvalid_adopt_final_timing.log`: locvalid production smoke timing.
- `locvalid_m2.log`, `locvalid_m3.log`: 24-sample and 138-scene board runs.
- `native_loc_module.log`, `native_loc_ab/timing.log`: rejected loc-native layout
  (numerically identical, about 0.07ms end-to-end regression).
- `native_feat_module.log`: three-geometry dense/native-feature bitwise A/B and
  gather timing.
- `native_feat_ab/timing.log`: alternating engine A/B (22.28 → 21.17ms).
- `native_feat_adopt_final.log`: final production graph smoke (21.18ms).
- `native_feat_final_check.log`, `native_feat_legacy_check.log`: 8-input native and
  5-input legacy plugin-path output checks.
- `native_feat_m2_final.log`, `native_feat_m3_final.log`: final-binary gate runs.
- `dfa_native_feat_graph_build.log`, `dfa_native_loc_graph_build.log`: graph surgery
  summaries.

See `deploy/artifacts/reports/dfa_locvalid.md` and
`deploy/artifacts/reports/dfa_native_layout.md` for conclusions and fingerprints.
