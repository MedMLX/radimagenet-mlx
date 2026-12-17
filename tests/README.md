# Real-reference tests

The Keras preprocessing, runner and full-graph parity tests use a chest X-ray at
`~/.cache/medmlx/test-data/chest_xray.jpg`. The recorder writes image-derived
inputs and reference outputs to `work/real-reference`, outside Git. The checked-in
application fixtures keep only model configuration and seeded-weight recipes.

Record the reference in an environment with TensorFlow 2.20.0, Keras 3.15.0, NumPy
and Pillow. Pass `--xray` to select a different chest X-ray.

```sh
python scripts/record_real_reference.py
```

Then run the tests in the project environment:

```sh
python -m pytest tests/test_preprocessing.py tests/test_medmlx.py \
  tests/test_applications.py tests/test_equivalence.py
```
