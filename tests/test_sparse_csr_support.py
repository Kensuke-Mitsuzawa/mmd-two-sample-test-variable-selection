import typing as ty
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from mmd_tst_variable_detector import (
    QuadraticKernelGaussianKernel,
    QuadraticMmdEstimator,
    SimpleDataset,
    InterpretableMmdTrainParameters,
    PytorchLightningDefaultArguments,
    BaselineMmdVariableDetector,
    RegSelectionVariableDetector,
    CrossValidationInterpretableVariableDetector,
    RegAggregationVariableDetector,
)
from mmd_tst_variable_detector.datasets import (
    FileBackendStaticDataset,
    FileBackendOneTimeLoadStaticDataset,
    FileBackendSensorSampleBasedDataset,
)
from mmd_tst_variable_detector.detection_algorithm.commons import RegularizationParameter
from mmd_tst_variable_detector.detection_algorithm.cross_validation_detector.commons import (
    CrossValidationAlgorithmParameter,
    CrossValidationTrainParameters,
    DistributedComputingParameter,
)


def _generate_sparse_bow_matrices(
    n_docs: int,
    vocab_size: int,
    diff_word_indices: ty.Sequence[int],
    density: float = 0.015,
    seed: int = 42,
) -> ty.Tuple[sp.csr_matrix, sp.csr_matrix]:
    """Generate synthetic Bag-of-Words CSR matrices X and Y with planted differential words."""
    rng = np.random.default_rng(seed)

    # Background sparse BoW counts (1..3)
    nnz_per_matrix = max(1, int(n_docs * vocab_size * density))
    rows_x = rng.integers(0, n_docs, size=nnz_per_matrix)
    cols_x = rng.integers(0, vocab_size, size=nnz_per_matrix)
    vals_x = rng.integers(1, 4, size=nnz_per_matrix).astype(np.float32)
    mat_x = sp.csr_matrix((vals_x, (rows_x, cols_x)), shape=(n_docs, vocab_size), dtype=np.float32)

    rows_y = rng.integers(0, n_docs, size=nnz_per_matrix)
    cols_y = rng.integers(0, vocab_size, size=nnz_per_matrix)
    vals_y = rng.integers(1, 4, size=nnz_per_matrix).astype(np.float32)
    mat_y = sp.csr_matrix((vals_y, (rows_y, cols_y)), shape=(n_docs, vocab_size), dtype=np.float32)

    # Plant strong signal on diff_word_indices in Y
    diff_rows = np.repeat(np.arange(n_docs), len(diff_word_indices))
    diff_cols = np.tile(np.array(list(diff_word_indices), dtype=np.int64), n_docs)
    diff_vals = rng.integers(5, 10, size=len(diff_rows)).astype(np.float32)
    signal_y = sp.csr_matrix((diff_vals, (diff_rows, diff_cols)), shape=(n_docs, vocab_size), dtype=np.float32)
    mat_y = (mat_y + signal_y).tocsr()

    return mat_x, mat_y
# end def


def test_csr_vs_dense_kernel_forward_backward_equivalence():
    """Verify CSR Gaussian kernel forward values, length scale, and gradients match dense."""
    mat_x, mat_y = _generate_sparse_bow_matrices(
        n_docs=40, vocab_size=60, diff_word_indices=[0, 1, 2], density=0.15, seed=10
    )
    ds_dense = SimpleDataset(mat_x.toarray(), mat_y.toarray(), mode_matrix="dense")
    ds_csr = SimpleDataset(mat_x, mat_y, mode_matrix="csr")

    assert not ds_dense.is_sparse_csr()
    assert ds_csr.is_sparse_csr()

    k_dense = QuadraticKernelGaussianKernel(
        ard_weights=torch.ones(60),
        heuristic_operation="mean",
    )
    k_dense.compute_length_scale_dataset(ds_dense, batch_size=40)

    k_csr = QuadraticKernelGaussianKernel(
        ard_weights=torch.ones(60),
        heuristic_operation="mean",
    )
    k_csr.compute_length_scale_dataset(ds_csr, batch_size=40)

    torch.testing.assert_close(k_csr.bandwidth.detach(), k_dense.bandwidth.detach(), atol=1e-3, rtol=1e-3)

    # Compare forward and backward gradients w.r.t. ard_weights on CPU (and CUDA if available)
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    x_d_all, y_d_all = ds_dense.get_all_samples()
    x_s_all, y_s_all = ds_csr.get_all_samples()
    assert x_s_all.is_sparse_csr and y_s_all.is_sparse_csr

    for dev in devices:
        torch.manual_seed(7)
        init_w = torch.rand(60, device=dev) + 0.2
        bw = k_dense.bandwidth.detach().to(dev)

        kd = QuadraticKernelGaussianKernel(ard_weights=init_w.clone(), bandwidth=bw.clone()).to(dev)
        ks = QuadraticKernelGaussianKernel(ard_weights=init_w.clone(), bandwidth=bw.clone()).to(dev)

        out_d = kd.compute_kernel_matrix(x_d_all.to(dev), y_d_all.to(dev))
        out_s = ks.compute_kernel_matrix(x_s_all.to(dev), y_s_all.to(dev))

        torch.testing.assert_close(out_s.kernel_matrix_container.k_xx, out_d.kernel_matrix_container.k_xx, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out_s.kernel_matrix_container.k_yy, out_d.kernel_matrix_container.k_yy, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out_s.kernel_matrix_container.k_xy, out_d.kernel_matrix_container.k_xy, atol=1e-4, rtol=1e-4)

        loss_d = (
            out_d.kernel_matrix_container.k_xx.mean()
            + out_d.kernel_matrix_container.k_yy.mean()
            - 2.0 * out_d.kernel_matrix_container.k_xy.mean()
        )
        loss_s = (
            out_s.kernel_matrix_container.k_xx.mean()
            + out_s.kernel_matrix_container.k_yy.mean()
            - 2.0 * out_s.kernel_matrix_container.k_xy.mean()
        )
        loss_d.backward()
        loss_s.backward()

        torch.testing.assert_close(ks.ard_weights.grad, kd.ard_weights.grad, atol=1e-4, rtol=1e-4)
    # end for
# end def


def test_all_dataset_handlers_mode_matrix_csr(tmp_path: Path):
    """Verify mode_matrix='csr' across all dataset handlers and DatasetGenerater."""
    mat_x, mat_y = _generate_sparse_bow_matrices(
        n_docs=20, vocab_size=50, diff_word_indices=[0, 1], density=0.1, seed=11
    )

    # Invalid mode_matrix raises ValueError
    with pytest.raises(ValueError):
        SimpleDataset(mat_x, mat_y, mode_matrix="invalid")  # type: ignore
    # end with

    # 1. RamBackendStaticDataset / SimpleDataset
    ds_ram = SimpleDataset(mat_x, mat_y, mode_matrix="csr")
    assert ds_ram.is_sparse_csr()
    assert ds_ram._x.is_sparse_csr
    assert ds_ram.get_dimension_flattened() == 50
    row_x, row_y = ds_ram[0]
    assert row_x.is_sparse and row_y.is_sparse

    col_x, col_y = ds_ram.get_samples_at_dimension_d(0)
    assert col_x.shape == (20,) and col_y.shape == (20,)

    _, ds_sub = ds_ram.get_subsample_dataset(n_samples=8, random_seed=42)
    assert ds_sub.is_sparse_csr() and len(ds_sub) == 8

    _, ds_boot = ds_ram.get_bootstrap_dataset(seed=42)
    assert ds_boot.is_sparse_csr() and len(ds_boot) == 20

    ds_sel = ds_ram.get_selected_variables_dataset([0, 1, 5])
    assert ds_sel.is_sparse_csr() and ds_sel.get_dimension_flattened() == 3

    ds_merged = ds_ram.merge_new_dataset(ds_sub)
    assert ds_merged.is_sparse_csr() and len(ds_merged) == 28

    split_res = ds_ram.split_train_and_test(train_ratio=0.7, random_seed=42)
    assert split_res.train_dataset.is_sparse_csr() and split_res.test_dataset.is_sparse_csr()

    # 2. FileBackendStaticDataset & FileBackendOneTimeLoadStaticDataset
    parent_dirs: ty.List[Path] = []
    dense_x = torch.from_numpy(mat_x.toarray())
    dense_y = torch.from_numpy(mat_y.toarray())
    for idx in range(6):
        d_dir = tmp_path / f"sample_{idx}"
        d_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"array": dense_x[idx]}, d_dir / "x.pt")
        torch.save({"array": dense_y[idx]}, d_dir / "y.pt")
        parent_dirs.append(d_dir)
    # end for

    ds_file = FileBackendStaticDataset(parent_dirs, mode_matrix="csr")
    assert ds_file.is_sparse_csr()
    fx, fy = ds_file[0]
    assert fx.is_sparse and fy.is_sparse
    assert ds_file.get_selected_variables_dataset((0, 1)).is_sparse_csr()
    assert ds_file.split_train_and_test(train_ratio=0.5).train_dataset.is_sparse_csr()

    ds_onetime = FileBackendOneTimeLoadStaticDataset(parent_dirs, mode_matrix="csr")
    ds_onetime_ram = ds_onetime.generate_dataset_on_ram()
    assert ds_onetime_ram.is_sparse_csr()
    assert ds_onetime_ram._data_tensor_x is not None and ds_onetime_ram._data_tensor_x.is_sparse_csr
    ox, oy = ds_onetime_ram[0]
    assert ox.is_sparse and oy.is_sparse
    ocx, ocy = ds_onetime_ram.get_samples_at_dimension_d(0)
    assert ocx.shape == (6,) and ocy.shape == (6,)

    # 3. FileBackendSensorSampleBasedDataset
    sensor_dirs: ty.List[Path] = []
    for idx in range(4):
        s_dir = tmp_path / f"sensor_{idx}"
        s_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"array": torch.eye(4, 6)}, s_dir / "x.pt")
        torch.save({"array": torch.eye(4, 6) * 2.0}, s_dir / "y.pt")
        sensor_dirs.append(s_dir)
    # end for
    ds_sensor = FileBackendSensorSampleBasedDataset(sensor_dirs, mode_matrix="csr")
    assert ds_sensor.is_sparse_csr()
    sx, sy = ds_sensor[0]
    assert sx.is_sparse_csr and sy.is_sparse_csr

    # 4. DatasetGenerater with scipy CSR + mode_matrix='csr' (when optional statsmodels is installed)
    try:
        from mmd_tst_variable_detector.datasets.dataset_generater import DatasetGenerater
        gen = DatasetGenerater(
            data_x=mat_x,
            data_y=mat_y,
            dataset_type_backend="ram",
            dataset_type_charactersitic="static",
            dataset_type_algorithm="sample_based",
            mode_matrix="csr",
        )
        gen_datasets = gen.get_dataset()
        assert len(gen_datasets) == 1 and gen_datasets[0].is_sparse_csr()
    except ModuleNotFoundError:
        pass
    # end try
# end def


def test_sparse_bow_all_four_mmd_executors():
    """Run all 4 MMD variable selection executors on thousands-degree sparse BoW data."""
    vocab_size = 3000
    n_docs = 80
    diff_words = [0, 1, 2, 3, 4]
    mat_x, mat_y = _generate_sparse_bow_matrices(
        n_docs=n_docs,
        vocab_size=vocab_size,
        diff_word_indices=diff_words,
        density=0.015,
        seed=101,
    )
    dataset = SimpleDataset(mat_x, mat_y, mode_matrix="csr")
    split = dataset.split_train_and_test(train_ratio=0.75, random_seed=42)
    ds_train = split.train_dataset
    ds_val = split.test_dataset

    kernel = QuadraticKernelGaussianKernel(
        ard_weights=torch.ones(vocab_size),
        heuristic_operation="mean",
    )
    kernel.compute_length_scale_dataset(ds_train, batch_size=60)
    estimator = QuadraticMmdEstimator(kernel_obj=kernel)

    base_params = InterpretableMmdTrainParameters(
        batch_size=40,
        is_use_log=1,
        frequency_epoch_trajectory_record=1,
    )
    pl_config = PytorchLightningDefaultArguments(max_epochs=2, accelerator="cpu")

    # 1. BaselineMmdVariableDetector
    baseline_det = BaselineMmdVariableDetector(
        estimator=estimator,
        training_parameter=base_params,
        pytorch_trainer_config=pl_config,
        n_permutation_test=10,
    )
    res_baseline = baseline_det.run_detection(training_dataset=ds_train, validation_dataset=ds_val)
    assert res_baseline.trained_ard_weights is not None
    assert len(res_baseline.trained_ard_weights) == vocab_size

    # 2. RegSelectionVariableDetector
    reg_sel_det = RegSelectionVariableDetector(
        estimator=estimator,
        base_training_parameter=base_params,
        pytorch_trainer_config=pl_config,
        candidate_regularization_parameters=[
            RegularizationParameter(0.01, 0.0),
            RegularizationParameter(0.1, 0.0),
        ],
        test_distance_functions=("sliced_wasserstein",),
        n_permutation_test=10,
    )
    res_reg_sel = reg_sel_det.run_detection(training_dataset=ds_train, validation_dataset=ds_val)
    assert len(res_reg_sel.trained_models) == 2

    # 3. CrossValidationInterpretableVariableDetector
    cv_algo_param = CrossValidationAlgorithmParameter(
        approach_regularization_parameter="fixed_range",
        candidate_regularization_parameter=[
            RegularizationParameter(0.01, 0.0),
            RegularizationParameter(0.1, 0.0),
        ],
        n_subsampling=2,
        n_permutation_test=10,
        is_attempt_all_weighting=False,
    )
    cv_train_param = CrossValidationTrainParameters(
        algorithm_parameter=cv_algo_param,
        base_training_parameter=base_params,
        distributed_parameter=DistributedComputingParameter(job_batch_size=2),
        computation_backend="single",
    )
    cv_det = CrossValidationInterpretableVariableDetector(
        pytorch_trainer_config=pl_config,
        training_parameter=cv_train_param,
        estimator=estimator,
        is_optimisation_after_variable_selection=False,
    )
    res_cv = cv_det.run_detection(training_dataset=ds_train, validation_dataset=ds_val)
    assert res_cv.array_s_hat is not None
    assert len(res_cv.array_s_hat) == vocab_size

    # 4. RegAggregationVariableDetector
    reg_agg_det = RegAggregationVariableDetector(
        estimator=estimator,
        regularization_grid=[0.01, 0.1],
        pytorch_trainer_config=pl_config,
        base_training_parameter=base_params,
        threshold=0.01,
        subsampling_splits=2,
        train_accelerator="cpu",
        distributed_mode="single",
    )
    res_reg_agg = reg_agg_det.run_detection(training_dataset=ds_train, validation_dataset=ds_val)
    assert len(res_reg_agg.aggregated_scores) == vocab_size
    assert len(res_reg_agg.regularization_path_weights) == 2
# end def


def test_sparse_bow_10k_documents_memory_safe():
    """Verify 10,000 documents x 10,000 vocabulary sparse BoW runs without OOM in CSR mode."""
    n_docs = 10000
    vocab_size = 10000
    mat_x, mat_y = _generate_sparse_bow_matrices(
        n_docs=n_docs,
        vocab_size=vocab_size,
        diff_word_indices=[0, 1, 2],
        density=0.002,
        seed=2027,
    )
    dataset = SimpleDataset(mat_x, mat_y, mode_matrix="csr")
    assert dataset.is_sparse_csr()
    assert len(dataset) == n_docs
    assert dataset.get_dimension_flattened() == vocab_size

    # Compute length scale on a subsample for speed in unit test, then run mini-batch detection
    _, sub_ds = dataset.get_subsample_dataset(n_samples=256, random_seed=42)
    kernel = QuadraticKernelGaussianKernel(
        ard_weights=torch.ones(vocab_size),
        heuristic_operation="mean",
    )
    kernel.compute_length_scale_dataset(sub_ds, batch_size=128)
    estimator = QuadraticMmdEstimator(kernel_obj=kernel)

    # Run 1 epoch with mini-batches over the 10k-doc x 10k-dim dataset
    train_params = InterpretableMmdTrainParameters(
        batch_size=500,
        is_use_log=1,
        frequency_epoch_trajectory_record=1,
    )
    pl_config = PytorchLightningDefaultArguments(max_epochs=1, accelerator="cpu")
    detector = BaselineMmdVariableDetector(
        estimator=estimator,
        training_parameter=train_params,
        pytorch_trainer_config=pl_config,
    )
    res = detector.run_detection(training_dataset=dataset, validation_dataset=sub_ds)
    assert res.trained_ard_weights is not None
    assert len(res.trained_ard_weights) == vocab_size
# end def
