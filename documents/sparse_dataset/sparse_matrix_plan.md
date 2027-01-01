# Implementation Plan: CSR Sparse Matrix Support (`mode_matrix="csr"`)

## Goal

Support high-dimensional bag-of-words document datasets (thousands to 10,000+ dimensions / documents) across all dataset handlers and all MMD variable selection executors without out-of-memory (OOM) errors, by introducing `mode_matrix: Literal["dense", "csr"] = "dense"` and keeping data in PyTorch CSR format (`torch.sparse_csr`) throughout the pipeline.

---

## Key Technical Findings (PyTorch 2.5.1 CSR Constraints)

Probing PyTorch 2.5.1's `torch.sparse_csr` implementation revealed several constraints that shape the design:
1. **No stride-based indexing/concatenation:** `x[row_ids, :]`, `x[:, col_idx]`, `torch.cat([x, y], dim=0)`, and `torch.mul(ard_weights, x)` all raise `RuntimeError` on CSR tensors.
2. **No default `DataLoader` collation or `pin_memory`:** PyTorch's default `collate_fn` (`torch.stack`) and `pin_memory=True` do not support sparse CSR/COO tensors.
3. **No built-in autograd for `torch.matmul(csr, csc)`:** Forward `torch.matmul(x_csr, y_csr.t())` works on both CPU and CUDA, but backward fails with `MmBackward0 returned an invalid gradient ... expected layout SparseCsc but got SparseCsr`.
4. **Sparsity & median heuristic:** On sparse BoW matrices (>95% zeros), per-dimension `median` pairwise distance is frequently `0.0`, and looping over $D = 10{,}000$ dimensions computing $O(N^2)$ matrices per dimension is prohibitively slow.

---

## Architecture & Proposed Changes

### 1. Core Sparse CSR Utilities & Differentiable Kernel Distance
**New file:** `mmd_tst_variable_detector/utils/sparse_utils.py`

A focused utility module encapsulating all CSR operations (zero full dense $(N, D)$ allocations):
- **Conversion:** `to_sparse_csr_tensor(data)` accepting `torch.Tensor` (dense, COO, or CSR), `scipy.sparse.spmatrix` / `sparray`, or `np.ndarray`, returning a 2D float32 `torch.sparse_csr` tensor.
- **Indexing & Manipulation (all $O(\text{nnz})$):**
  - `csr_row_slice(tensor_csr, row_indices)` — slices rows via `crow_indices`, `col_indices`, `values`.
  - `csr_col_slice(tensor_csr, col_indices)` — filters and remaps columns (used by `get_selected_variables_dataset`).
  - `csr_get_column(tensor_csr, col_idx)` — extracts a 1D dense column of length $N$ (used by `get_samples_at_dimension_d`).
  - `csr_cat_rows(tensors)` — vertically concatenates CSR tensors (used by `merge_new_dataset`).
  - `csr_get_row_as_coo(tensor_csr, row_idx)` / `csr_collate_fn(batch)` — collates per-sample sparse 1D rows into a 2D `torch.sparse_csr` batch tensor for `DataLoader`.
- **Differentiable Weighted Squared L2 Distance:** `SparseWeightedSqL2Distance(torch.autograd.Function)` computing:
  $$D_{ij} = \sum_{d=0}^{D-1} \alpha_d (X_{id} - Y_{jd})^2 = \|X_i\|_\alpha^2 + \|Y_j\|_\alpha^2 - 2 (X_\alpha Y^T)_{ij}$$
  where $\alpha_d = w_d^2 / \sigma_d^2$ (differentiable w.r.t. `ard_weights`):
  - **Forward:** Row norms in $O(\text{nnz})$ via `scatter_add_`; cross-term via `torch.matmul(x_scaled_csr, y_csr.t()).to_dense()` (CPU & CUDA).
  - **Backward:** Analytical gradient w.r.t. $\alpha_d$ computed via row-chunked `sparse @ dense` products (keeping peak memory $O(\text{nnz} + N \cdot M + B \cdot D)$ with chunk size $B$, never allocating full $(N, D)$).
- **Fast Vectorized Length Scale (`mean` heuristic):** `sparse_mean_sq_distance_per_dim(x_csr, y_csr, ard_weights)` computing exact per-dimension mean squared pairwise distances in a single $O(\text{nnz})$ pass via first/second moments ($\sum x_{id}, \sum x_{id}^2, \sum y_{jd}, \sum y_{jd}^2$).

---

### 2. Dataset Handlers (`mode_matrix: Literal["dense", "csr"] = "dense"`)

Add `mode_matrix: ty.Literal["dense", "csr"] = "dense"` (validated on init) to all dataset handlers:

1. `mmd_tst_variable_detector/datasets/base.py`:
   - Define `ModeMatrixType = ty.Literal["dense", "csr"]` and `mode_matrix` attribute + `is_sparse_csr() -> bool` helper on `BaseDataset`.
2. `mmd_tst_variable_detector/datasets/ram_backend_static_dataset.py` (`RamBackendStaticDataset` / `SimpleDataset`):
   - Accept `mode_matrix: ModeMatrixType = "dense"` and `scipy.sparse` inputs in `__init__`.
   - When `mode_matrix == "csr"`: convert/store `_x`, `_y` as 2D `torch.sparse_csr`; implement `__getitem__`, `get_all_samples`, `get_samples_at_dimension_d`, `merge_new_dataset`, `get_subsample_dataset`, `get_bootstrap_dataset`, `get_selected_variables_dataset`, and `split_train_and_test` using `sparse_utils` without densifying, propagating `mode_matrix="csr"`.
3. `mmd_tst_variable_detector/datasets/file_backend_static_dataset.py` (`FileBackendStaticDataset`):
   - Accept and propagate `mode_matrix: ModeMatrixType = "dense"`.
   - Support loading sparse `.pt` tensors (or converting loaded 1D/2D tensors to sparse when `mode_matrix == "csr"`), including sparse `selected_variables` slicing and `get_samples_at_dimension_d`.
4. `mmd_tst_variable_detector/datasets/file_onetime_load_backend_static_dataset.py` (`FileBackendOneTimeLoadStaticDataset`):
   - Accept and propagate `mode_matrix: ModeMatrixType = "dense"`.
   - In `generate_dataset_on_ram()`: when `mode_matrix == "csr"`, build `_data_tensor_x` and `_data_tensor_y` directly as 2D `torch.sparse_csr` tensors instead of allocating dense `torch.zeros((N, D))`.
5. `mmd_tst_variable_detector/datasets/sensor_sample_based_dataset.py` (`FileBackendSensorSampleBasedDataset`):
   - Accept and propagate `mode_matrix: ModeMatrixType = "dense"`, returning CSR tensors when `mode_matrix == "csr"`.
6. `mmd_tst_variable_detector/datasets/dataset_generater.py` (`DatasetGenerater`):
   - Accept `mode_matrix: ModeMatrixType = "dense"` and `scipy.sparse` inputs, forwarding `mode_matrix` to the constructed dataset class.

*(Note: `RamFlexibleBackendStaticDataset` is completely commented out in the repository and will be left untouched.)*

---

### 3. Kernels & Length Scale Computation

1. `mmd_tst_variable_detector/kernels/base.py` (`BaseKernelLengthScaleSettings`):
   - In `compute_length_scale_dataset`: pass `collate_fn=csr_collate_fn` to `DataLoader` when `dataset.is_sparse_csr()`; guard `torch.count_nonzero(x - y)` for CSR tensors.
   - In `iter_call_length_scale`: check `torch.isnan(x.values()).sum()` when `x.is_sparse_csr`.
2. `mmd_tst_variable_detector/kernels/gaussian_kernel.py` (`QuadraticKernelGaussianKernel`):
   - In `_compute_kernel_matrix_dim`: when `x.is_sparse_csr` (and `coordinate_size == 1`), bypass the dense Triton fused kernel and compute `d_xx`, `d_yy`, `d_xy` via `SparseWeightedSqL2Distance` with $\alpha = w^2 / \sigma^2$, then `k = torch.exp(-d)`.
   - In `_compute_kernel_matrix_single`: support CSR via `SparseWeightedSqL2Distance`.
   - In `_get_median_dim`: when `x.is_sparse_csr`, use `sparse_mean_sq_distance_per_dim` for `heuristic_operation == "mean"`, and CSC column extraction for `heuristic_operation == "median"` (skipping all-zero columns).
   - In `_get_median_single`: when `x.is_sparse_csr`, compute pairwise squared distances via `SparseWeightedSqL2Distance` without densifying `(x, y)`.

---

### 4. Detectors, DataLoaders & Permutation Tests

1. `mmd_tst_variable_detector/detection_algorithm/interpretable_mmd_detector.py`:
   - In `LegacyInterpretableMmdDetector` and `InterpretableMmdDetector` (`train_dataloader`, `val_dataloader`, `__check_initial_mmd`):
     - Pass `collate_fn=csr_collate_fn` when `dataset.is_sparse_csr()`.
     - Set `pin_memory=(self.device.type == "cuda" and not dataset.is_sparse_csr())`.
2. `mmd_tst_variable_detector/detection_algorithm/utils/permutation_tests.py` & `mmd_tst_variable_detector/utils/permutation_test_runner.py`:
   - Guard sparse 1D row subtraction/comparison (`torch.count_nonzero`) in `permutation_tests()`.
   - In `PermutationTest` (`__stack_tensor`, `__sample_null_batch_dask_func`, `__compute_statistic_batch`), pass `collate_fn=csr_collate_fn` when `dataset.is_sparse_csr()`, and convert the (small, selected-variable) sparse slice to dense NumPy only when required by external dense-only distance functions (`sliced_wasserstein`, `sinkhorn`).

---

## Assumptions & Tradeoffs

1. **Recommended `heuristic_operation` for BoW sparse data:** For high-dimensional sparse BoW features, `heuristic_operation="mean"` is both fast ($O(\text{nnz})$ vectorized) and avoids all-zero median bandwidths. Both `"mean"` and `"median"` will work, with `"mean"` used in the high-dimensional BoW tests.
2. **Batch size for 10,000 documents:** Quadratic MMD forms $(B \times B)$ Gram matrices per batch. Keeping $(N \times D)$ sparse in CSR avoids OOM on the dataset; for $N = 10{,}000$ documents, using mini-batches (e.g. `batch_size=256` or `512`) keeps Gram matrices tiny as well.
3. **Kernel scope:** Initial CSR kernel support targets `QuadraticKernelGaussianKernel` (the kernel used by all four MMD variable selection executors). Other kernels (`LaplaceKernel`, `MaternKernel`, etc.) are unchanged unless requested.

---

## Verification Plan

**New test file:** `tests/test_sparse_csr_support.py`

1. **Numerical equivalence test (CSR vs Dense):**
   - On a medium dataset ($N=60, D=50$), verify `SparseWeightedSqL2Distance` forward values AND backward gradients w.r.t. `ard_weights` match the dense `QuadraticKernelGaussianKernel` to `atol=1e-5` on CPU (and CUDA if available).
2. **Dataset handler tests (`mode_matrix="csr"`):**
   - Test `RamBackendStaticDataset` (`SimpleDataset`), `FileBackendStaticDataset`, `FileBackendOneTimeLoadStaticDataset`, `FileBackendSensorSampleBasedDataset`, and `DatasetGenerater` with `mode_matrix="csr"` (covering `__getitem__`, `get_subsample_dataset`, `get_selected_variables_dataset`, `merge_new_dataset`, `split_train_and_test`, `get_samples_at_dimension_d`, `generate_dataset_on_ram`, and `scipy.sparse.csr_matrix` input).
3. **High-dimensional sparse BoW tests across ALL 4 MMD variable selection executors:**
   - Generate synthetic sparse bag-of-words datasets with **thousands of dimensions** (e.g., $D = 3{,}000\text{--}10{,}000$, ~1–2% density, planted differential vocabulary terms) and run:
     1. `BaselineMmdVariableDetector`
     2. `RegSelectionVariableDetector`
     3. `CrossValidationInterpretableVariableDetector`
     4. `RegAggregationVariableDetector`
   - Assert each executor completes cleanly without OOM, produces valid `ard_weights` of length $D$, and recovers non-empty selected variables.
4. **Regression check:**
   - Run existing dense dataset and detector tests (`tests/datasets/`, `tests/kernels/`, `tests/detection_algorithm/`) to confirm zero regressions in `mode_matrix="dense"`.
