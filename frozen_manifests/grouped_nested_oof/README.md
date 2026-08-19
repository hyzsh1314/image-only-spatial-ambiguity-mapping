# Frozen spatial validation, ablation, and grouped nested OOF protocol

This directory was created before the new model fits and quantitative spatial-map
analysis. It contains 2,155 non-test images in
1,977 frozen groups. The previously opened held-out test
role is excluded.

For each of 3 outer folds, every group appears exactly once as outer
test. Early stopping is restricted to the fold-specific inner-validation groups.
`leakage_audit.csv` must contain only passing rows before training begins.

The protocol and method-comparison claim rule are immutable. Any later deviation
must be written to a new stage, never edited into this frozen stage.
