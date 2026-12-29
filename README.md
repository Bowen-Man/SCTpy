# SCTpy

SCTransform normalization for raw UMI counts in Python, with NumPy/SciPy,
AnnData support and optional CuPy GPU fitting. Current version: **0.1.0a4 (alpha)**.

## Install

Python 3.10 or later. The PyPI distribution is `sct-python`; the import is `sctpy`:

```bash
python -m pip install "sct-python[anndata]==0.1.0a4"
```

## Quickstart

Use raw, nonnegative integer counts from an AnnData layer:

```python
from sctpy import SCTConfig, fit_transform_anndata, write_anndata

result = fit_transform_anndata(
    adata,
    layer="counts",
    config=SCTConfig.r_v2(),
)
write_anndata(adata, result, n_top_genes=2000)
```

The adapter preserves cell/gene identities and writes SCT outputs to AnnData.
The array API, `fit_transform`, also accepts dense NumPy or SciPy CSR/CSC counts
with explicit gene/cell names. Use `SCTConfig.r_v2()` for the documented v2 profile;
plain `SCTConfig()` selects the research defaults.

## GPU

Install `"sct-python[anndata,gpu]==0.1.0a4"` for CUDA 13 or
`"sct-python[anndata,gpu-cu12]==0.1.0a4"` for CUDA 12, then select:

```python
config = SCTConfig.r_v2(cox_reid_backend="cupy", cox_reid_batch_size=512)
```

CuPy accelerates dispersion fitting and can compute Pearson residuals, summaries
and corrected UMI counts for large float64 blocks. Inputs and outputs stay on
the CPU. Use `residual_output="summary"` to skip storing the dense residual matrix.

## Optional acceleration for sparse counts

Install `"sct-python[anndata,jit]==0.1.0a4"` for the CPU example below.
Use the array API to enable JIT compilation. This example starts from a
SciPy sparse raw UMI layer in AnnData and returns gene summaries, HVG ranks
and sparse corrected counts.

```python
from sctpy import SCTConfig, fit_transform, write_anndata

result = fit_transform(
    adata.layers["counts"].T.tocsr(),
    gene_names=adata.var_names.tolist(),
    cell_names=adata.obs_names.tolist(),
    config=SCTConfig.r_v2(residual_output="summary"),
    return_corrected_umi=True,
    jit_input=True,
    jit_correction=True,
)
write_anndata(adata, result, n_top_genes=2000)
```

Summary mode omits dense residuals. Writing this result removes any existing
`sct_residuals` layer. Use the quickstart above for PCA on residuals.
For CuPy, install the matching GPU extra as well, set `cox_reid_backend="cupy"`
in `SCTConfig.r_v2` and replace `jit_correction=True` with `jit_offset=True`.
Compilation adds first-call overhead. See the [API reference](docs/API.md)
for input requirements and the two-worker CPU option.

## Scope and documentation

SCTpy provides dispersion fitting, regularization, Pearson residuals, HVG ranking
and optional corrected UMI counts. Batch models, extra covariates and a full GPU
pipeline are outside the current release.

See the [API reference](docs/API.md), [method specification](docs/SCT_V2_SPEC.md),
[validation](docs/VALIDATION.md), [GPU details](docs/RAPIDS_INTEGRATION.md)
and [licensing and provenance](docs/LICENSING.md). Method references include
[Hafemeister & Satija (2019)](https://doi.org/10.1186/s13059-019-1874-1)
and [Choudhary & Satija (2022)](https://doi.org/10.1186/s13059-021-02584-9).

## Development

```bash
python -m pip install -e ".[test,lint,anndata]"
ruff check .
ruff format --check .
mypy
python -m pytest
```

## License

[MIT](LICENSE). Copyright (c) 2026 Bowen Man.
