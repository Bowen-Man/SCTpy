# API reference

All names below are imported from `sctpy`. Counts must be raw, finite,
nonnegative integers. Fitting returns an `SCTResult`; writing an AnnData object
is a separate operation. The [README](../README.md) provides installation and examples.

## `fit_transform`

```python
fit_transform(
    counts, *, gene_names, cell_names, matrix_orientation="genes_by_cells",
    config=None, selection=None, return_corrected_umi=False,
    corrected_umi_depth=None, batch=None, covariates=None,
    cox_reid_workers=1, jit_correction=False, jit_offset=False, jit_input=False,
) -> SCTResult
```

| Parameter | Meaning |
|---|---|
| `counts` | CPU dense NumPy or SciPy CSR/CSC count matrix. |
| `gene_names` | Unique gene names in physical matrix order. |
| `cell_names` | Unique cell names in physical matrix order. |
| `matrix_orientation` | `"genes_by_cells"` or `"cells_by_genes"`. Array results use genes × cells. |
| `config` | `SCTConfig`; `None` uses the research defaults. Use `SCTConfig.r_v2()` for the documented v2 profile. |
| `selection` | A compatible `SelectionManifest` to replay fitting selections, or `None` to create one. |
| `return_corrected_umi` | Whether to reconstruct corrected counts. |
| `corrected_umi_depth` | Positive fixed target depth; `None` uses the median input library size. Requires `return_corrected_umi=True`. |
| `batch`, `covariates` | Reserved arguments. Non-`None` values are unsupported in this release. |
| `cox_reid_workers` | Use 1 or 2 workers. Two workers require batched NumPy Cox–Reid fitting and may increase memory use. |
| `jit_correction` | Accelerate residual summaries and corrected counts for large sparse NumPy v2 fits with float64 summaries and `return_corrected_umi=True`. With two workers this also requires successful JIT input preparation. |
| `jit_offset` | Compile host-side offset score calculations for CuPy fitting. |
| `jit_input` | Fuse v2 input checks and row statistics for eligible genes × cells CSR matrices with contiguous int32 values, indices and row pointers. |

The JIT options use the `sct-python[jit]` extra with NumPy 2 and add compilation
time on first use. Unsupported layouts use the standard path. The array API
exposes these options directly. For AnnData, see the
[sparse layer example](../README.md#optional-acceleration-for-sparse-counts).

Fitting selections limit parameter-estimation work. Results retain the input gene
and cell identities. Ineligible genes have NaN residuals and HVG ranks. Sparse
inputs stay sparse for validation and reductions; residual blocks are dense.

## `fit_transform_anndata`

```python
fit_transform_anndata(
    adata, *, layer=None, config=None, selection=None,
    return_corrected_umi=False, corrected_umi_depth=None,
) -> SCTResult
```

| Parameter | Meaning |
|---|---|
| `adata` | AnnData-compatible object with cells × genes counts, `obs_names` and `var_names`. |
| `layer` | Named count layer; `None` reads `.X`. |
| `config`, `selection` | Same fitting configuration and manifest contract as `fit_transform`. |
| `return_corrected_umi`, `corrected_umi_depth` | Same corrected-count options as `fit_transform`. |

This function reads the object without mutating it. Inputs and results are
CPU-resident. CUDA-backed counts raise `ImplicitDeviceTransferError`; the
explicit CuPy fitting backend can still transfer bounded internal blocks.

## `write_anndata`

```python
write_anndata(adata, result, *, n_top_genes=3000, copy=False) -> AnnData | None
```

| Parameter | Meaning |
|---|---|
| `adata` | In-memory AnnData object with exactly the fitted names and order. |
| `result` | `SCTResult` to write. |
| `n_top_genes` | Positive number of HVGs to mark, capped by the available ranking. |
| `copy` | `False` writes in place and returns `None`; `True` returns a modified copy. |

Writes HVG annotations and `sct_*` parameters to `.var`, metadata to `.uns["sct"]`,
and available outputs to `.layers["sct_residuals"]` and
`.layers["sct_corrected_umi"]` in cells × genes order. It replaces prior SCT
outputs while preserving `.X`, `.raw` and unrelated layers. Summary-only results
remove a previous residual layer. Backed objects require `to_memory()`; views
require `copy=True`. Subset to eligible genes or HVGs before PCA.

## `SCTConfig`

An immutable configuration dataclass. Constructor defaults below describe the
research mode. Prefer `SCTConfig.r_v2()` when using the v2 profile.

| Field | Default | Meaning |
|---|---|---|
| `min_cells` | `5` | Minimum detection count for gene eligibility. |
| `n_genes` | `2000` | Requested fitting genes; `None` uses all eligible genes. |
| `n_cells` | `2000` | Requested fitting cells; `None` uses all cells. |
| `seed` | `1448145` | Selection RNG seed. |
| `clip_range` | `None` | Residual `(low, high)` clipping bounds, or the mode's automatic range. |
| `fit_method` | `"nb_mle"` | `"nb_mle"` or `"cox_reid"`. |
| `bandwidth_adjust` | `3.0` | Positive smoothing-bandwidth multiplier. |
| `outlier_mad_threshold` | `10.0` | Positive parameter-outlier threshold. |
| `dispersion_regularization` | `"native"` | `"native"` or `"sct_v2"` dispersion regularization. |
| `regularization_method` | `"native"` | `"native"` or `"r_stats"` smoother. |
| `regularization_support` | `"extrapolate"` | `"extrapolate"` or `"clamp"` outside smoother support. |
| `theta_postprocess` | `"none"` | `"none"` or `"moment_ratio"`. |
| `theta_moment_ratio_threshold` | `1e-3` | Positive moment-ratio postprocessing threshold. |
| `theta_min` | `1e-4` | Positive lower dispersion-size bound. |
| `theta_max` | `1e8` | Upper bound, larger than `theta_min`. |
| `optimizer_maxiter` | `200` | Positive optimizer/root iteration limit. |
| `optimizer_ftol` | `1e-10` | NB optimizer function tolerance. |
| `optimizer_gtol` | `1e-6` | NB optimizer gradient tolerance. |
| `residual_block_size` | `256` | Positive number of genes per residual block. |
| `residual_output` | `"full"` | `"full"` stores residuals; `"summary"` retains statistics and ranks. |
| `residual_dtype` | `"float64"` | `"float64"` or `"float32"` residual computation/storage. Fitting and summary reductions remain float64. |
| `cox_reid_gene_bin_size` | `None` | Optional local dispersion-trend bin size. |
| `cox_reid_batch_size` | `None` | Optional positive batch size for dispersion roots. |
| `cox_reid_backend` | `"numpy"` | `"numpy"` or `"cupy"`. CuPy requires batched Cox–Reid fitting and also accelerates large float64 residual blocks. |

`SCTConfig.r_v2(*, min_cells=5, n_genes=2000, n_cells=2000, seed=1448145,
residual_block_size=256, residual_output="full", residual_dtype="float64",
cox_reid_batch_size=64, cox_reid_backend="numpy")` accepts the corresponding
fields above and selects Cox–Reid fitting, gene-bin size 500, `sct_v2`
regularization, `r_stats` smoothing, clamped support and moment-ratio
postprocessing. It does not change the constructor defaults.

The read-only `statistical_mode` property reports `"native"`, `"r_v2"` or
`"experimental"` for the configuration. The [CuPy backend](RAPIDS_INTEGRATION.md)
can compute Pearson residuals, summaries and corrected UMI counts on the GPU.
Outputs remain CPU arrays or sparse matrices.

## `SCTResult`

Immutable result container returned by fitting functions. Gene-length arrays
follow `gene_names`; cell-length arrays follow `cell_names`.

| Attributes | Contents |
|---|---|
| `gene_names`, `cell_names` | Physical input identities. |
| `selection`, `config` | Fitting manifest and configuration. |
| `library_size` | Per-cell library totals. |
| `gene_mean`, `gene_variance`, `detection_count`, `geometric_mean` | Per-gene input statistics. |
| `raw_intercept`, `raw_theta`, `regularized_intercept`, `regularized_theta`, `slope` | Model parameters. |
| `poisson_gene`, `eligible_gene`, `selected_gene`, `converged`, `theta_postprocessed`, `parameter_outlier` | Per-gene masks and fitting flags. |
| `fit_objective`, `fit_iterations`, `fit_message`, `fit_status` | Fitting diagnostics. |
| `residuals` | Dense genes × cells residuals, or `None` in summary mode. |
| `corrected_umi`, `corrected_umi_depth` | Optional integer CSR counts and their target depth. |
| `residual_mean`, `residual_variance` | Per-gene residual summaries. |
| `hvg_order`, `hvg_rank` | HVG ordering and per-gene ranks. |
| `clip_range`, `nonzero_median`, `regularization_bandwidth` | Numeric settings/statistics used by the fit. |
| `timing` | Recorded stage durations in seconds. |

- `highly_variable_genes(n_top_genes)` returns up to that many gene names in
  ranked order; `n_top_genes` must be positive.
- `parameter_dict()` returns copies of raw intercept, slope, raw theta and the
  regularized intercept/theta arrays.

## `SelectionManifest` and `create_selection_manifest`

Normally use `result.selection`, then pass it to a subsequent fit of the same
input. It stores physical fitting indices and names, independently of matrix
storage format. `to_dict()` produces a JSON-compatible mapping;
`SelectionManifest.from_dict(value)` reconstructs it from that mapping.

Constructor fields are `schema_version`, `seed`, `algorithm`, `source_shape`
(genes, cells), `selected_gene_indices`, `selected_gene_names`,
`selected_cell_indices`, `selected_cell_names`, `min_cells`, `requested_genes`
and `requested_cells`. Index/name fields are tuples; requested sizes can be `None`.

For callers supplying precomputed gene statistics:

```python
create_selection_manifest(
    *, counts_gxc, gene_names, cell_names, eligible_genes, geometric_mean,
    min_cells, requested_genes, requested_cells, seed,
) -> SelectionManifest
```

| Parameter | Meaning |
|---|---|
| `counts_gxc` | CPU genes × cells count matrix. |
| `gene_names`, `cell_names` | Ordered identities matching that matrix. |
| `eligible_genes` | Boolean mask of shape `(n_genes,)`. |
| `geometric_mean` | Per-gene geometric-mean array of shape `(n_genes,)`. |
| `min_cells` | Detection threshold recorded in the manifest. |
| `requested_genes`, `requested_cells` | Requested fitting sizes, or `None` for all available entries. |
| `seed` | Selection RNG seed. |

Replaying a manifest validates indices, names, ordering, eligibility and its
detection threshold against the supplied input.

## Other exports

- `ImplicitDeviceTransferError` is a `TypeError` subclass raised by the AnnData
  adapter for CUDA-backed counts that would require a hidden host transfer.
- `__version__` is the installed distribution version, or `"0+unknown"` for an
  unpackaged source tree.
