import typing as ty
import numpy as np
import scipy.sparse as sp
import torch


ModeMatrixType = ty.Literal["dense", "csr"]


def validate_mode_matrix(mode_matrix: str) -> ModeMatrixType:
    """Validate mode_matrix argument is either 'dense' or 'csr'."""
    if mode_matrix not in ("dense", "csr"):
        raise ValueError(f"mode_matrix must be either 'dense' or 'csr', got '{mode_matrix}'.")
    # end if
    return ty.cast(ModeMatrixType, mode_matrix)
# end def


def to_sparse_csr_tensor(
    data: ty.Any,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert dense/sparse torch tensor, numpy array, or scipy sparse matrix to a 2D CSR tensor."""
    if sp.issparse(data):
        csr = data.tocsr()
        crow = torch.from_numpy(np.asarray(csr.indptr, dtype=np.int64))
        col = torch.from_numpy(np.asarray(csr.indices, dtype=np.int64))
        vals = torch.from_numpy(np.asarray(csr.data)).to(dtype=dtype)
        return torch.sparse_csr_tensor(crow, col, vals, size=csr.shape, dtype=dtype)
    # end if

    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data)
    # end if

    if not isinstance(data, torch.Tensor):
        raise TypeError(f"Unsupported data type for CSR conversion: {type(data)}")
    # end if

    if data.is_sparse_csr:
        return torch.sparse_csr_tensor(
            data.crow_indices().to(torch.int64),
            data.col_indices().to(torch.int64),
            data.values().to(dtype=dtype),
            size=data.shape,
            dtype=dtype,
            device=data.device,
        )
    # end if

    if data.is_sparse:
        if data.ndim == 1:
            data = data.unsqueeze(0)
        # end if
        return data.to(dtype=dtype).to_sparse_csr()
    # end if

    # Dense torch.Tensor
    if data.ndim == 1:
        data = data.unsqueeze(0)
    elif data.ndim == 3:
        data = torch.flatten(data, start_dim=1)
    elif data.ndim != 2:
        raise ValueError(f"Expected 1D, 2D, or 3D tensor for CSR conversion, got shape {data.shape}.")
    # end if

    return data.to(dtype=dtype).to_sparse_csr()
# end def


def to_sparse_1d_coo_tensor(
    data: ty.Any,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert a 1D (or flattenable 2D) sample tensor/array to a 1D coalesced sparse COO tensor."""
    if sp.issparse(data):
        csr = data.tocsr()
        if csr.shape[0] == 1:
            indices = torch.from_numpy(np.asarray(csr.indices, dtype=np.int64)).unsqueeze(0)
            vals = torch.from_numpy(np.asarray(csr.data)).to(dtype=dtype)
            return torch.sparse_coo_tensor(indices, vals, size=(csr.shape[1],), dtype=dtype).coalesce()
        # end if
        flat_size = csr.shape[0] * csr.shape[1]
        coo = csr.tocoo()
        flat_idx = np.asarray(coo.row, dtype=np.int64) * csr.shape[1] + np.asarray(coo.col, dtype=np.int64)
        indices = torch.from_numpy(flat_idx).unsqueeze(0)
        vals = torch.from_numpy(np.asarray(coo.data)).to(dtype=dtype)
        return torch.sparse_coo_tensor(indices, vals, size=(flat_size,), dtype=dtype).coalesce()
    # end if

    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data)
    # end if

    if not isinstance(data, torch.Tensor):
        raise TypeError(f"Unsupported sample type for sparse 1D conversion: {type(data)}")
    # end if

    if data.is_sparse_csr:
        if data.shape[0] == 1:
            return csr_get_row_as_coo(data, 0).to(dtype=dtype)
        # end if
        coo = data.to_sparse_coo().coalesce()
        n_cols = data.shape[1]
        flat_idx = coo.indices()[0] * n_cols + coo.indices()[1]
        return torch.sparse_coo_tensor(
            flat_idx.unsqueeze(0),
            coo.values().to(dtype=dtype),
            size=(data.shape[0] * n_cols,),
            dtype=dtype,
            device=data.device,
        ).coalesce()
    # end if

    if data.is_sparse:
        coo = data.coalesce()
        if coo.ndim == 1:
            return torch.sparse_coo_tensor(
                coo.indices(),
                coo.values().to(dtype=dtype),
                size=coo.shape,
                dtype=dtype,
                device=coo.device,
            ).coalesce()
        elif coo.ndim == 2:
            n_cols = coo.shape[1]
            flat_idx = coo.indices()[0] * n_cols + coo.indices()[1]
            return torch.sparse_coo_tensor(
                flat_idx.unsqueeze(0),
                coo.values().to(dtype=dtype),
                size=(coo.shape[0] * n_cols,),
                dtype=dtype,
                device=coo.device,
            ).coalesce()
        else:
            raise ValueError(f"Unsupported sparse COO ndim={coo.ndim} for 1D conversion.")
        # end if
    # end if

    # Dense tensor
    flat = torch.flatten(data).to(dtype=dtype)
    return flat.to_sparse_coo().coalesce()
# end def


def clone_csr_tensor(tensor_csr: torch.Tensor) -> torch.Tensor:
    """Safely clone a 2D CSR tensor (PyTorch copy.deepcopy fails on sparse_csr storage)."""
    return torch.sparse_csr_tensor(
        tensor_csr.crow_indices().clone(),
        tensor_csr.col_indices().clone(),
        tensor_csr.values().clone(),
        size=tensor_csr.shape,
        dtype=tensor_csr.values().dtype,
        device=tensor_csr.device,
    )
# end def


def csr_get_row_as_coo(tensor_csr: torch.Tensor, row_idx: int) -> torch.Tensor:
    """Extract a single row from a 2D CSR tensor as a 1D coalesced sparse COO tensor."""
    crow = tensor_csr.crow_indices()
    col = tensor_csr.col_indices()
    vals = tensor_csr.values()
    n_cols = tensor_csr.shape[1]

    start = int(crow[row_idx].item())
    end = int(crow[row_idx + 1].item())
    row_cols = col[start:end].to(torch.int64).unsqueeze(0)
    row_vals = vals[start:end]
    return torch.sparse_coo_tensor(
        row_cols,
        row_vals,
        size=(n_cols,),
        dtype=vals.dtype,
        device=vals.device,
    ).coalesce()
# end def


def csr_row_slice(tensor_csr: torch.Tensor, row_indices: ty.Sequence[int]) -> torch.Tensor:
    """Slice arbitrary rows from a 2D CSR tensor in O(sub_nnz) time without densifying."""
    crow = tensor_csr.crow_indices()
    col = tensor_csr.col_indices()
    vals = tensor_csr.values()
    n_cols = tensor_csr.shape[1]
    device = tensor_csr.device
    dtype = vals.dtype

    n_out_rows = len(row_indices)
    if n_out_rows == 0:
        return torch.sparse_csr_tensor(
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=dtype, device=device),
            size=(0, n_cols),
            dtype=dtype,
            device=device,
        )
    # end if

    idx_tensor = torch.as_tensor(list(row_indices), dtype=torch.int64, device=device)
    starts = crow[idx_tensor].tolist()
    ends = crow[idx_tensor + 1].tolist()

    lengths = [e - s for s, e in zip(starts, ends)]
    new_crow = torch.zeros(n_out_rows + 1, dtype=torch.int64, device=device)
    new_crow[1:] = torch.cumsum(torch.tensor(lengths, dtype=torch.int64, device=device), dim=0)

    total_nnz = int(new_crow[-1].item())
    if total_nnz == 0:
        new_col = torch.empty(0, dtype=torch.int64, device=device)
        new_vals = torch.empty(0, dtype=dtype, device=device)
    else:
        col_chunks = [col[s:e] for s, e in zip(starts, ends) if e > s]
        val_chunks = [vals[s:e] for s, e in zip(starts, ends) if e > s]
        new_col = torch.cat(col_chunks).to(torch.int64)
        new_vals = torch.cat(val_chunks)
    # end if

    return torch.sparse_csr_tensor(
        new_crow,
        new_col,
        new_vals,
        size=(n_out_rows, n_cols),
        dtype=dtype,
        device=device,
    )
# end def


def csr_col_slice(tensor_csr: torch.Tensor, col_indices: ty.Sequence[int]) -> torch.Tensor:
    """Slice arbitrary columns from a 2D CSR tensor in O(nnz) time without densifying."""
    n_rows, n_cols = tensor_csr.shape
    crow = tensor_csr.crow_indices().to(torch.int64)
    col = tensor_csr.col_indices().to(torch.int64)
    vals = tensor_csr.values()
    device = tensor_csr.device
    dtype = vals.dtype

    n_selected = len(col_indices)
    if n_selected == 0 or vals.numel() == 0:
        return torch.sparse_csr_tensor(
            torch.zeros(n_rows + 1, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=dtype, device=device),
            size=(n_rows, n_selected),
            dtype=dtype,
            device=device,
        )
    # end if

    selected_tensor = torch.as_tensor(list(col_indices), dtype=torch.int64, device=device)
    col_map = torch.full((n_cols,), -1, dtype=torch.int64, device=device)
    col_map[selected_tensor] = torch.arange(n_selected, dtype=torch.int64, device=device)

    mapped_cols = col_map[col]
    mask = mapped_cols >= 0

    row_lengths = crow[1:] - crow[:-1]
    row_ids = torch.repeat_interleave(
        torch.arange(n_rows, dtype=torch.int64, device=device),
        row_lengths,
    )

    kept_rows = row_ids[mask]
    kept_cols = mapped_cols[mask]
    kept_vals = vals[mask]

    if kept_vals.numel() == 0:
        return torch.sparse_csr_tensor(
            torch.zeros(n_rows + 1, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=dtype, device=device),
            size=(n_rows, n_selected),
            dtype=dtype,
            device=device,
        )
    # end if

    # Ensure canonical CSR order (sorted by row, then column)
    sort_keys = kept_rows * n_selected + kept_cols
    order = torch.argsort(sort_keys)
    kept_rows = kept_rows[order]
    kept_cols = kept_cols[order]
    kept_vals = kept_vals[order]

    counts = torch.bincount(kept_rows, minlength=n_rows)
    new_crow = torch.zeros(n_rows + 1, dtype=torch.int64, device=device)
    new_crow[1:] = torch.cumsum(counts, dim=0)

    return torch.sparse_csr_tensor(
        new_crow,
        kept_cols,
        kept_vals,
        size=(n_rows, n_selected),
        dtype=dtype,
        device=device,
    )
# end def


def coo_1d_select_indices(tensor_coo: torch.Tensor, selected_indices: ty.Sequence[int]) -> torch.Tensor:
    """Slice selected indices from a 1D sparse COO tensor without densifying."""
    coo = tensor_coo.coalesce()
    n_cols = coo.shape[0]
    device = coo.device
    dtype = coo.values().dtype
    n_selected = len(selected_indices)

    if n_selected == 0 or coo._nnz() == 0:
        return torch.sparse_coo_tensor(
            torch.empty((1, 0), dtype=torch.int64, device=device),
            torch.empty(0, dtype=dtype, device=device),
            size=(n_selected,),
            dtype=dtype,
            device=device,
        ).coalesce()
    # end if

    selected_tensor = torch.as_tensor(list(selected_indices), dtype=torch.int64, device=device)
    col_map = torch.full((n_cols,), -1, dtype=torch.int64, device=device)
    col_map[selected_tensor] = torch.arange(n_selected, dtype=torch.int64, device=device)

    mapped = col_map[coo.indices()[0]]
    mask = mapped >= 0
    return torch.sparse_coo_tensor(
        mapped[mask].unsqueeze(0),
        coo.values()[mask],
        size=(n_selected,),
        dtype=dtype,
        device=device,
    ).coalesce()
# end def


def csr_get_column(tensor_csr: torch.Tensor, col_idx: int) -> torch.Tensor:
    """Extract a single column from a 2D CSR tensor as a 1D dense tensor of length N."""
    n_rows = tensor_csr.shape[0]
    crow = tensor_csr.crow_indices().to(torch.int64)
    col = tensor_csr.col_indices().to(torch.int64)
    vals = tensor_csr.values()
    device = tensor_csr.device

    out = torch.zeros(n_rows, dtype=vals.dtype, device=device)
    if vals.numel() == 0:
        return out
    # end if

    match_positions = torch.nonzero(col == col_idx, as_tuple=False).flatten()
    if match_positions.numel() == 0:
        return out
    # end if

    # Find the row for each matching nnz position via binary search on crow[1:]
    row_ids = torch.searchsorted(crow[1:], match_positions, right=True)
    out[row_ids] = vals[match_positions]
    return out
# end def


def csr_cat_rows(tensors: ty.Sequence[torch.Tensor]) -> torch.Tensor:
    """Vertically concatenate a sequence of 2D CSR tensors with identical column count."""
    assert len(tensors) > 0, "tensors must be non-empty."
    n_cols = tensors[0].shape[1]
    device = tensors[0].device
    dtype = tensors[0].values().dtype

    crow_parts: ty.List[torch.Tensor] = [torch.zeros(1, dtype=torch.int64, device=device)]
    col_parts: ty.List[torch.Tensor] = []
    val_parts: ty.List[torch.Tensor] = []
    nnz_offset = 0
    total_rows = 0

    for t in tensors:
        assert t.is_sparse_csr, "All tensors must be CSR."
        assert t.shape[1] == n_cols, f"Column mismatch: {t.shape[1]} != {n_cols}"
        c = t.crow_indices().to(torch.int64)
        crow_parts.append(c[1:] + nnz_offset)
        col_parts.append(t.col_indices().to(torch.int64))
        val_parts.append(t.values().to(dtype=dtype))
        nnz_offset += int(c[-1].item())
        total_rows += t.shape[0]
    # end for

    new_crow = torch.cat(crow_parts)
    new_col = torch.cat(col_parts) if nnz_offset > 0 else torch.empty(0, dtype=torch.int64, device=device)
    new_vals = torch.cat(val_parts) if nnz_offset > 0 else torch.empty(0, dtype=dtype, device=device)

    return torch.sparse_csr_tensor(
        new_crow,
        new_col,
        new_vals,
        size=(total_rows, n_cols),
        dtype=dtype,
        device=device,
    )
# end def


def stack_1d_sparse_rows_to_csr(rows: ty.Sequence[torch.Tensor]) -> torch.Tensor:
    """Stack a sequence of 1D sparse COO (or 1D dense) tensors into a 2D CSR tensor."""
    assert len(rows) > 0, "rows must be non-empty."
    n_rows = len(rows)
    first = rows[0]
    n_cols = first.shape[-1]
    device = first.device
    dtype = first.values().dtype if first.is_sparse else first.dtype

    lengths: ty.List[int] = []
    col_parts: ty.List[torch.Tensor] = []
    val_parts: ty.List[torch.Tensor] = []

    for r in rows:
        if r.is_sparse:
            coo = r.coalesce()
            idx = coo.indices()[0].to(torch.int64)
            v = coo.values().to(dtype=dtype)
        elif r.is_sparse_csr:
            idx = r.col_indices().to(torch.int64)
            v = r.values().to(dtype=dtype)
        else:
            flat = r.flatten().to(dtype=dtype)
            nz = torch.nonzero(flat, as_tuple=False).flatten().to(torch.int64)
            idx = nz
            v = flat[nz]
        # end if
        lengths.append(int(v.numel()))
        if v.numel() > 0:
            col_parts.append(idx)
            val_parts.append(v)
        # end if
    # end for

    new_crow = torch.zeros(n_rows + 1, dtype=torch.int64, device=device)
    new_crow[1:] = torch.cumsum(torch.tensor(lengths, dtype=torch.int64, device=device), dim=0)
    if col_parts:
        new_col = torch.cat(col_parts)
        new_vals = torch.cat(val_parts)
    else:
        new_col = torch.empty(0, dtype=torch.int64, device=device)
        new_vals = torch.empty(0, dtype=dtype, device=device)
    # end if

    return torch.sparse_csr_tensor(
        new_crow,
        new_col,
        new_vals,
        size=(n_rows, n_cols),
        dtype=dtype,
        device=device,
    )
# end def


def csr_collate_fn(
    batch: ty.List[ty.Tuple[torch.Tensor, torch.Tensor]],
) -> ty.Tuple[torch.Tensor, torch.Tensor]:
    """DataLoader collate_fn that collates (x_row, y_row) pairs into 2D CSR batch tensors."""
    xs = [pair[0] for pair in batch]
    ys = [pair[1] for pair in batch]
    return stack_1d_sparse_rows_to_csr(xs), stack_1d_sparse_rows_to_csr(ys)
# end def


def csr_count_nonzero_diff(x_csr: torch.Tensor, y_csr: torch.Tensor) -> int:
    """Count non-zero entries in (x - y) for CSR tensors without densifying."""
    if x_csr.shape != y_csr.shape:
        return 1
    # end if
    diff_coo = (x_csr.to_sparse_coo() - y_csr.to_sparse_coo()).coalesce()
    return int(torch.count_nonzero(diff_coo.values()).item())
# end def


class SparseWeightedSqL2Distance(torch.autograd.Function):
    """Differentiable weighted squared L2 distance for 2D CSR tensors.

    Computes:
        D_{ij} = sum_d alpha_d * (X_{id} - Y_{jd})^2
               = ||X_i||_alpha^2 + ||Y_j||_alpha^2 - 2 * (X * diag(alpha) * Y^T)_{ij}

    Never allocates a full dense (N, D) or (M, D) matrix in forward or backward.
    """

    @staticmethod
    def forward(
        ctx: ty.Any,
        x_csr: torch.Tensor,
        y_csr: torch.Tensor,
        alpha: torch.Tensor,
        chunk_size: int = 256,
    ) -> torch.Tensor:
        device = alpha.device
        dtype = alpha.dtype
        n_x, n_dim = x_csr.shape
        n_y = y_csr.shape[0]

        x_crow = x_csr.crow_indices().to(torch.int64)
        x_cols = x_csr.col_indices().to(torch.int64)
        x_vals = x_csr.values().to(dtype=dtype)

        y_crow = y_csr.crow_indices().to(torch.int64)
        y_cols = y_csr.col_indices().to(torch.int64)
        y_vals = y_csr.values().to(dtype=dtype)

        x_row_lengths = x_crow[1:] - x_crow[:-1]
        y_row_lengths = y_crow[1:] - y_crow[:-1]
        x_row_ids = torch.repeat_interleave(
            torch.arange(n_x, dtype=torch.int64, device=device),
            x_row_lengths,
        )
        y_row_ids = torch.repeat_interleave(
            torch.arange(n_y, dtype=torch.int64, device=device),
            y_row_lengths,
        )

        # Row weighted squared norms: O(nnz)
        x_sq_norm = torch.zeros(n_x, dtype=dtype, device=device)
        if x_vals.numel() > 0:
            x_sq_norm.scatter_add_(0, x_row_ids, alpha[x_cols] * (x_vals * x_vals))
        # end if

        y_sq_norm = torch.zeros(n_y, dtype=dtype, device=device)
        if y_vals.numel() > 0:
            y_sq_norm.scatter_add_(0, y_row_ids, alpha[y_cols] * (y_vals * y_vals))
        # end if

        # Weighted inner product: X_alpha @ Y^T -> dense (N, M)
        if x_vals.numel() > 0 and y_vals.numel() > 0:
            x_scaled_vals = x_vals * alpha[x_cols]
            x_scaled_csr = torch.sparse_csr_tensor(
                x_crow,
                x_cols,
                x_scaled_vals,
                size=(n_x, n_dim),
                dtype=dtype,
                device=device,
            )
            y_typed_csr = torch.sparse_csr_tensor(
                y_crow,
                y_cols,
                y_vals,
                size=(n_y, n_dim),
                dtype=dtype,
                device=device,
            )
            xy_inner = torch.matmul(x_scaled_csr, y_typed_csr.t()).to_dense()
        else:
            xy_inner = torch.zeros((n_x, n_y), dtype=dtype, device=device)
        # end if

        dist_sq = x_sq_norm.unsqueeze(1) + y_sq_norm.unsqueeze(0) - 2.0 * xy_inner
        dist_sq = torch.clamp(dist_sq, min=0.0)

        ctx.save_for_backward(
            x_crow, x_cols, x_vals, x_row_ids,
            y_crow, y_cols, y_vals, y_row_ids,
            alpha,
        )
        ctx.n_x = n_x
        ctx.n_y = n_y
        ctx.n_dim = n_dim
        ctx.chunk_size = chunk_size
        return dist_sq
    # end def

    @staticmethod
    def backward(
        ctx: ty.Any,
        grad_output: torch.Tensor,
    ) -> ty.Tuple[None, None, torch.Tensor, None]:
        (
            x_crow, x_cols, x_vals, x_row_ids,
            y_crow, y_cols, y_vals, y_row_ids,
            alpha,
        ) = ctx.saved_tensors
        n_x: int = ctx.n_x
        n_y: int = ctx.n_y
        n_dim: int = ctx.n_dim
        chunk_size: int = ctx.chunk_size

        dtype = alpha.dtype
        device = alpha.device
        u = grad_output.to(dtype=dtype)

        grad_alpha = torch.zeros(n_dim, dtype=dtype, device=device)

        # Term 1: from x_sq_norm
        if x_vals.numel() > 0:
            u_row_sum = u.sum(dim=1)
            grad_alpha.scatter_add_(0, x_cols, u_row_sum[x_row_ids] * (x_vals * x_vals))
        # end if

        # Term 2: from y_sq_norm
        if y_vals.numel() > 0:
            u_col_sum = u.sum(dim=0)
            grad_alpha.scatter_add_(0, y_cols, u_col_sum[y_row_ids] * (y_vals * y_vals))
        # end if

        # Term 3: from -2.0 * X_alpha @ Y^T -> -2 * sum_{i,j} u_{ij} X_{id} Y_{jd}
        if x_vals.numel() > 0 and y_vals.numel() > 0:
            y_typed_csr = torch.sparse_csr_tensor(
                y_crow,
                y_cols,
                y_vals,
                size=(n_y, n_dim),
                dtype=dtype,
                device=device,
            )
            # y_t_csr has shape (D, M) in CSR format so torch.mm(y_t_csr, dense(M, B)) -> dense(D, B)
            y_t_csr = y_typed_csr.to_sparse_coo().t().coalesce().to_sparse_csr()

            for c_start in range(0, n_x, chunk_size):
                c_end = min(c_start + chunk_size, n_x)
                nnz_start = int(x_crow[c_start].item())
                nnz_end = int(x_crow[c_end].item())
                if nnz_start == nnz_end:
                    continue
                # end if

                u_chunk_t = u[c_start:c_end].t().contiguous()  # (M, B)
                # (D, M) @ (M, B) -> (D, B)
                uy_t = torch.mm(y_t_csr, u_chunk_t)

                chunk_cols = x_cols[nnz_start:nnz_end]
                chunk_vals = x_vals[nnz_start:nnz_end]
                chunk_local_rows = x_row_ids[nnz_start:nnz_end] - c_start

                contrib = -2.0 * chunk_vals * uy_t[chunk_cols, chunk_local_rows]
                grad_alpha.scatter_add_(0, chunk_cols, contrib)
            # end for
        # end if

        return None, None, grad_alpha, None
    # end def
# end class


def sparse_weighted_sq_l2_distance(
    x_csr: torch.Tensor,
    y_csr: torch.Tensor,
    alpha: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute differentiable weighted squared L2 distance between 2D CSR tensors."""
    return SparseWeightedSqL2Distance.apply(x_csr, y_csr, alpha, chunk_size)
# end def


def sparse_mean_sq_distance_per_dim(
    x_csr: torch.Tensor,
    y_csr: torch.Tensor,
    ard_weights: torch.Tensor,
) -> torch.Tensor:
    """Vectorized O(nnz) computation of per-dimension mean squared pairwise distance * D.

    Matches QuadraticKernelGaussianKernel._get_median_dim(..., heuristic_operation='mean')
    without allocating any (N, N) or (N, D) dense matrices.
    """
    n_x, n_dim = x_csr.shape
    n_y = y_csr.shape[0]
    device = ard_weights.device
    dtype = ard_weights.dtype

    w_sq = ard_weights.detach().flatten().to(dtype=dtype, device=device) ** 2

    x_cols = x_csr.col_indices().to(torch.int64).to(device)
    x_vals = x_csr.values().to(dtype=dtype, device=device)
    y_cols = y_csr.col_indices().to(torch.int64).to(device)
    y_vals = y_csr.values().to(dtype=dtype, device=device)

    sum_x = torch.zeros(n_dim, dtype=dtype, device=device)
    sum_x2 = torch.zeros(n_dim, dtype=dtype, device=device)
    if x_vals.numel() > 0:
        sum_x.scatter_add_(0, x_cols, x_vals)
        sum_x2.scatter_add_(0, x_cols, x_vals * x_vals)
    # end if

    sum_y = torch.zeros(n_dim, dtype=dtype, device=device)
    sum_y2 = torch.zeros(n_dim, dtype=dtype, device=device)
    if y_vals.numel() > 0:
        sum_y.scatter_add_(0, y_cols, y_vals)
        sum_y2.scatter_add_(0, y_cols, y_vals * y_vals)
    # end if

    # Pairwise squared distance sums per dimension (before w_d^2 scaling)
    s_xx = 2.0 * n_x * sum_x2 - 2.0 * (sum_x * sum_x)
    s_yy = 2.0 * n_y * sum_y2 - 2.0 * (sum_y * sum_y)
    s_xy = n_y * sum_x2 + n_x * sum_y2 - 2.0 * (sum_x * sum_y)

    total_pairs = float(n_x * n_x + n_y * n_y + n_x * n_y)
    mean_sq = torch.clamp((s_xx + s_yy + s_xy) / total_pairs, min=0.0)
    return (mean_sq * w_sq * float(n_dim)).reshape(ard_weights.shape)
# end def
