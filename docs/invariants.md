# Verified Invariants

This document summarizes the runtime contracts verified by SMT (`QF_LIA`) proofs in `tests/proofs/` and property-based tests in `tests/test_properties.py`.

## 1. TensorFlow `SAME` Spatial Padding (`same_padding.smt2`)

For every positive input size $S \ge 1$, kernel width $K \ge 1$, and stride $T \in \{1, 2, 3, 4\}$, `radimagenet_mlx.mlx_model._same_padding_widths` computes:

- Output width $O = \lceil S / T \rceil = \lfloor (S + T - 1) / T \rfloor \ge 1$, satisfying $(O - 1) T < S \le O T$.
- Total padding $P = \max((O - 1) T + K - S, 0)$, split as `before` $= \lfloor P / 2 \rfloor$ and `after` $= P - \text{before}$.

The Z3 proof (`tests/proofs/same_padding.smt2`) establishes:

- Nonnegativity: `before >= 0` and `after >= 0`.
- Odd-pixel placement: `0 <= after - before <= 1` (extra padding goes after).
- Window coverage: `before + S + after >= (O - 1) * T + K`, so every output window stays in bounds.
- Output size preservation: whenever padding is nonzero (`P > 0`), `(before + S + after - K) // T + 1 == O`.

## 2. Architectural Downsampling & Minimum Input Size (`spatial_downsample.smt2`)

Each backbone family in `radimagenet_mlx.graph.ARCHITECTURES` enforces a `minimum_size` before execution (`RadImageNetMlx._forward`):

- **ResNet50** (`minimum_size = 32`): five $\lceil S / 2 \rceil$ downsampling stages keep the spatial map at least $1 \times 1$ for all $S \ge 32$.
- **DenseNet121** (`minimum_size = 32`): two $\lceil S / 2 \rceil$ stem stages followed by three $\lfloor S / 2 \rfloor$ transition pools keep the spatial map at least $1 \times 1$ for all $S \ge 32$.
- **InceptionV3 & InceptionResNetV2** (`minimum_size = 75`): seven `VALID` downsampling stages ($\lfloor(S - 1)/2\rfloor$, $S - 2$, $\lfloor(S - 1)/2\rfloor$, $S - 2$, and three $\lfloor(S - 1)/2\rfloor$ reductions) remain $\ge 1$ at every stage for all $S \ge 75$, and collapse to `0` at $S = 74$ (tight bound).

## 3. Atomic Artifact Publication & Rollback (`publication_rollback.smt2`)

`radimagenet_mlx.medmlx._write_features` delegates staging, hard-link backups, target replacement, and stale-artifact removal to `medmlx_core.files.publish` (covering commits `e8af53b` and `7c1cc57`):

- Staged files and backup links live in a private temporary directory, isolating publication from pre-existing dot-prefixed symlinks in the output folder.
- On completion, active roles (`features`, `metadata`, plus `spatial_features` / `predictions` when `output_selection="all"`) hold the newly written outputs and inactive stale roles are removed.
- On failure at any replacement or stale-removal step, reverse-order rollback restores every role to its exact prior state (existing bytes preserved, newly created files removed).

## 4. Slot-Indexed DAG Liveness (`dag_liveness.smt2`)

`RadImageNetMlx._build_plan` compiles a static slot-indexed execution schedule for each requested `target` (`spatial` or `output`) and caches the `mx.compile` function in `RadImageNetMlx._compiled`:

- Intermediate tensor slots are cleared (`None`) only after their final consumer in the prefix completes (`release_step == last_use_step >= read_step > prod_step`).
- `spatial_slot` is excluded from consumer-release clearing so downstream head nodes (e.g. `GlobalAveragePooling2D` before `Dense`) never drop `spatial` before `(output, spatial)` returns.
