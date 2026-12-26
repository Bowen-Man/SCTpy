# SCTpy

SCTransform normalization for raw UMI counts in Python, with NumPy/SciPy,
AnnData support and optional CuPy GPU fitting. Current version: **0.1.0a3 (alpha)**.

## Install

Python 3.10 or later. The PyPI distribution is `sct-python`; the import is `sctpy`:

```bash
python -m pip install "sct-python[anndata]==0.1.0a3"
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

Install `"sct-python[anndata,gpu]==0.1.0a3"` for CUDA 13 or
`"sct-python[anndata,gpu-cu12]==0.1.0a3"` for CUDA 12, then select:

```python
config = SCTConfig.r_v2(cox_reid_backend="cupy", cox_reid_batch_size=512)
```

CuPy accelerates dispersion fitting and can compute Pearson residuals, summaries
and corrected UMI counts for large float64 blocks. Inputs and outputs stay on
the CPU. Use `residual_output="summary"` to skip storing the dense residual matrix.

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
