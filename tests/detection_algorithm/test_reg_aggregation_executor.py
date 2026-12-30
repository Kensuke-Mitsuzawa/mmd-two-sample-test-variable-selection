import typing as ty
from pathlib import Path
from unittest.mock import MagicMock
import pytest
import torch
import numpy as np

from mmd_tst_variable_detector.detection_algorithm.base import BaseVariableDetector
from mmd_tst_variable_detector.detection_algorithm.reg_aggregation_executor import (
    RegAggregationVariableDetector,
    RegAggregationExecutor,
    RegAggregationAlgorithmParameter,
    RegAggregationTaskRequest,
    RegAggregationTaskResult,
    RegAggregationDetectionResult,
    RegAggregator,
    transform_score_identity,
    transform_score_bounded,
    execute_optimization_task_reg_aggregation,
    # Legacy aliases
    PathAggregationVariableDetector,
    PathAggregationExecutor,
    PathAggregationAlgorithmParameter,
    PathAggregationTaskRequest,
    PathAggregationTaskResult,
    PathAggregationDetectionResult,
    PathAggregator,
    execute_optimization_task_path_aggregation,
)
from mmd_tst_variable_detector.datasets import SimpleDataset
from mmd_tst_variable_detector.kernels.gaussian_kernel import QuadraticKernelGaussianKernel
from mmd_tst_variable_detector.mmd_estimator.mmd_estimator import QuadraticMmdEstimator
from mmd_tst_variable_detector import (
    InterpretableMmdTrainParameters,
    PytorchLightningDefaultArguments,
)
from mmd_tst_variable_detector.detection_algorithm.commons import (
    InterpretableMmdTrainResult,
    TrajectoryRecord,
    TrainingStatistics,
)
from mmd_tst_variable_detector.utils.post_process_logger import PostProcessLoggerHandler
from tests import data_generator


def test_inheritance_and_alias():
    """Verify RegAggregationVariableDetector inherits BaseVariableDetector and aliases exist."""
    assert issubclass(RegAggregationVariableDetector, BaseVariableDetector)
    assert RegAggregationExecutor is RegAggregationVariableDetector
    # Verify legacy aliases
    assert PathAggregationVariableDetector is RegAggregationVariableDetector
    assert PathAggregationExecutor is RegAggregationVariableDetector
    assert PathAggregationAlgorithmParameter is RegAggregationAlgorithmParameter
    assert PathAggregationTaskRequest is RegAggregationTaskRequest
    assert PathAggregationTaskResult is RegAggregationTaskResult
    assert PathAggregationDetectionResult is RegAggregationDetectionResult
    assert PathAggregator is RegAggregator
    assert execute_optimization_task_path_aggregation is execute_optimization_task_reg_aggregation
# end def


def test_algorithm_parameters_validation():
    """Verify validation constraints in RegAggregationAlgorithmParameter."""
    params = RegAggregationAlgorithmParameter(
        regularization_grid=[0.5, 0.01, 0.1],
        threshold=0.05,
        weight_transformation="bounded",
    )
    assert params.threshold == 0.05
    assert params.weight_transformation == "bounded"
    assert params.subsampling_splits == 1

    with pytest.raises(Exception):
        # threshold must be > 0.0
        RegAggregationAlgorithmParameter(
            regularization_grid=[0.1],
            threshold=-0.5,
        )
    # end with
# end def


def test_score_transformations():
    """Verify mathematical transformations rho(t)."""
    weights = torch.tensor([0.0, 1.0, 3.0])
    
    # Identity: rho(t) = t
    out_identity = transform_score_identity(weights)
    assert torch.equal(out_identity, weights)

    # Bounded: rho(t) = t / (1 + t)
    out_bounded = transform_score_bounded(weights)
    assert torch.allclose(out_bounded, torch.tensor([0.0, 0.5, 0.75]))
# end def


def test_aggregator_logic():
    """Verify reg aggregation math and variable selection."""
    params = RegAggregationAlgorithmParameter(
        regularization_grid=[0.1, 1.0],
        threshold=0.2,
        weight_transformation="identity",
        path_weights=[0.5, 0.5],
    )
    aggregator = RegAggregator(parameters=params)

    # Two tasks for two lambdas
    dummy_results = [
        RegAggregationTaskResult(
            task_id="t1",
            lambda_val=0.1,
            split_index=0,
            is_success=True,
            trained_ard_weights=[0.6, 0.1],
        ),
        RegAggregationTaskResult(
            task_id="t2",
            lambda_val=1.0,
            split_index=0,
            is_success=True,
            trained_ard_weights=[0.2, 0.0],
        ),
    ]

    res = aggregator.aggregate_path_weights(task_results=dummy_results, dimension_size=2)
    # Average score for dim 0: 0.5 * 0.6 + 0.5 * 0.2 = 0.4
    # Average score for dim 1: 0.5 * 0.1 + 0.5 * 0.0 = 0.05
    assert np.isclose(res.aggregated_scores[0], 0.4)
    assert np.isclose(res.aggregated_scores[1], 0.05)

    # Selection with tau = 0.2: only dim 0 should be selected
    selected = aggregator.select_variables(res.aggregated_scores)
    assert selected == [0]
# end def


def test_worker_optimization_routine_execution():
    """Verify execute_optimization_task_reg_aggregation on small dataset."""
    torch.cuda.is_available = lambda: False
    (t_x, t_y), _ = data_generator.test_data_xy_linear(
        dim_size=4, sample_size=30, ratio_dependent_variables=0.25, random_seed=42
    )
    dataset = SimpleDataset(t_x, t_y)

    initial_ard = torch.ones(dataset.get_dimension_flattened())
    kernel = QuadraticKernelGaussianKernel(ard_weights=initial_ard)
    kernel.compute_length_scale_dataset(dataset, batch_size=len(dataset))
    kernel.set_length_scale()
    estimator = QuadraticMmdEstimator(kernel)

    base_params = InterpretableMmdTrainParameters(is_use_log=1)
    pl_config = PytorchLightningDefaultArguments(max_epochs=2, accelerator="cpu")

    request = RegAggregationTaskRequest(
        task_id="test_worker_1",
        lambda_val=0.05,
        split_index=0,
        estimator=estimator,
        dataset_train=dataset,
        dataset_validation=None,
        training_parameter=base_params,
        pytorch_trainer_config=pl_config,
    )

    result = execute_optimization_task_reg_aggregation(request)
    assert isinstance(result, RegAggregationTaskResult)
    assert result.is_success is True
    assert len(result.trained_ard_weights) == 4
    assert all(w >= 0.0 for w in result.trained_ard_weights)
# end def


def test_end_to_end_single_cpu_detection():
    """Verify full RegAggregationVariableDetector pipeline on single CPU."""
    torch.cuda.is_available = lambda: False
    (t_x, t_y), ground_truth = data_generator.test_data_xy_linear(
        dim_size=6, sample_size=40, ratio_dependent_variables=0.33, random_seed=123
    )
    dataset = SimpleDataset(t_x, t_y)

    initial_ard = torch.ones(dataset.get_dimension_flattened())
    kernel = QuadraticKernelGaussianKernel(ard_weights=initial_ard)
    kernel.compute_length_scale_dataset(dataset, batch_size=len(dataset))
    kernel.set_length_scale()
    estimator = QuadraticMmdEstimator(kernel)

    base_params = InterpretableMmdTrainParameters(is_use_log=1)
    pl_config = PytorchLightningDefaultArguments(max_epochs=2, accelerator="cpu")

    detector = RegAggregationVariableDetector(
        estimator=estimator,
        regularization_grid=[0.01, 0.1],
        pytorch_trainer_config=pl_config,
        base_training_parameter=base_params,
        threshold=0.01,
        weight_transformation="identity",
        train_accelerator="cpu",
        distributed_mode="single",
    )

    result = detector.run_detection(training_dataset=dataset)

    assert isinstance(result, RegAggregationDetectionResult)
    assert len(result.aggregated_scores) == 6
    assert len(result.regularization_path_weights) == 2
    assert len(result.regularization_grid) == 2
    assert "execution_time_total_seconds" in result.execution_metadata
    assert result.execution_metadata["num_tasks_total"] == 2
# end def


def test_end_to_end_subsampling_detection():
    """Verify RegAggregationVariableDetector with subsampling splits B=2."""
    torch.cuda.is_available = lambda: False
    (t_x, t_y), _ = data_generator.test_data_xy_linear(
        dim_size=5, sample_size=50, ratio_dependent_variables=0.2, random_seed=999
    )
    dataset = SimpleDataset(t_x, t_y)

    initial_ard = torch.ones(dataset.get_dimension_flattened())
    kernel = QuadraticKernelGaussianKernel(ard_weights=initial_ard)
    kernel.compute_length_scale_dataset(dataset, batch_size=len(dataset))
    kernel.set_length_scale()
    estimator = QuadraticMmdEstimator(kernel)

    base_params = InterpretableMmdTrainParameters(is_use_log=1)
    pl_config = PytorchLightningDefaultArguments(max_epochs=2, accelerator="cpu")

    detector = RegAggregationVariableDetector(
        estimator=estimator,
        regularization_grid=[0.05, 0.2],
        pytorch_trainer_config=pl_config,
        base_training_parameter=base_params,
        threshold=0.02,
        subsampling_splits=2,
        subsampling_ratio=0.8,
        weight_transformation="bounded",
        train_accelerator="cpu",
        distributed_mode="single",
    )

    result = detector.run_detection(training_dataset=dataset)

    assert isinstance(result, RegAggregationDetectionResult)
    assert len(result.aggregated_scores) == 5
    assert result.execution_metadata["num_tasks_total"] == 4
    assert result.execution_metadata["weight_transformation"] == "bounded"
# end def


def test_end_to_end_dask_cpu_detection():
    """Verify RegAggregationVariableDetector with Dask CPU concurrent execution."""
    from distributed import Client, LocalCluster
    cluster = LocalCluster(n_workers=2, threads_per_worker=1, processes=True)
    client = Client(cluster)
    try:
        (t_x, t_y), _ = data_generator.test_data_xy_linear(
            dim_size=4, sample_size=30, ratio_dependent_variables=0.25, random_seed=777
        )
        dataset = SimpleDataset(t_x, t_y)

        initial_ard = torch.ones(dataset.get_dimension_flattened())
        kernel = QuadraticKernelGaussianKernel(ard_weights=initial_ard)
        kernel.compute_length_scale_dataset(dataset, batch_size=len(dataset))
        kernel.set_length_scale()
        estimator = QuadraticMmdEstimator(kernel)

        base_params = InterpretableMmdTrainParameters(is_use_log=1)
        pl_config = PytorchLightningDefaultArguments(max_epochs=2, accelerator="cpu")

        detector = RegAggregationVariableDetector(
            estimator=estimator,
            regularization_grid=[0.01, 0.1],
            pytorch_trainer_config=pl_config,
            base_training_parameter=base_params,
            threshold=0.01,
            train_accelerator="cpu",
            distributed_mode="dask",
            dask_client=client,
        )

        result = detector.run_detection(training_dataset=dataset)
        assert isinstance(result, RegAggregationDetectionResult)
        assert len(result.aggregated_scores) == 4
        assert result.execution_metadata["distributed_mode"] == "dask"
    finally:
        client.close()
        cluster.close()
    # end try
# end def


def test_post_process_logger_reg_aggregation_task_result(tmp_path: Path):
    """Verify PostProcessLoggerHandler logs RegAggregationTaskResult (success & failure) to MLflow."""
    from mlflow.tracking import MlflowClient

    path_mlflow = tmp_path / "mlruns"
    path_mlflow.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"file://{path_mlflow.as_posix()}"

    handler = PostProcessLoggerHandler(
        loggers=["mlflow"],
        logger2config={
            "mlflow": {
                "save_dir": path_mlflow.as_posix(),
                "tracking_uri": tracking_uri,
            }
        },
    )

    train_params = InterpretableMmdTrainParameters(is_use_log=1)
    train_result = InterpretableMmdTrainResult(
        ard_weights_kernel_k=torch.tensor([0.8, 0.2, 0.05]),
        mmd_estimator={},
        training_stats=TrainingStatistics(global_step=2, nan_frequency=0),
        trajectory_record_training=[
            TrajectoryRecord(epoch=0, mmd=0.1, var=0.05, ratio=0.45, loss=-0.45),
            TrajectoryRecord(epoch=1, mmd=0.2, var=0.04, ratio=1.0, loss=-1.0),
        ],
        trajectory_record_validation=[
            TrajectoryRecord(epoch=0, mmd=0.09, var=0.05, ratio=0.4, loss=-0.4),
            TrajectoryRecord(epoch=1, mmd=0.18, var=0.04, ratio=0.9, loss=-0.9),
        ],
        training_parameter=train_params,
    )

    task_success = RegAggregationTaskResult(
        task_id="lambda_1.000000e-02-split_0",
        lambda_val=0.01,
        split_index=0,
        is_success=True,
        trained_ard_weights=[0.8, 0.2, 0.05],
        loss_final=-1.0,
        execution_time_seconds=1.25,
        execution_time_cpu=0.95,
        epoch=1,
        training_parameter=train_params,
        training_result=train_result,
    )
    task_failure = RegAggregationTaskResult(
        task_id="lambda_1.000000e-01-split_0",
        lambda_val=0.1,
        split_index=0,
        is_success=False,
        trained_ard_weights=[0.0, 0.0, 0.0],
        loss_final=0.0,
        execution_time_seconds=0.5,
        execution_time_cpu=0.4,
        epoch=0,
        training_parameter=train_params,
        training_result=None,
    )

    exp_name = "test_task_result_exp"
    for task_res in (task_success, task_failure):
        loggers = handler.initialize_logger(
            run_name=task_res.get_job_id_string(),
            group_name=exp_name,
        )
        handler.log(loggers=loggers, target_object=task_res)
    # end for

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(exp_name)
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    runs_by_name = {r.info.run_name: r for r in runs}
    assert set(runs_by_name.keys()) == {
        "lambda_1.000000e-02-split_0",
        "lambda_1.000000e-01-split_0",
    }

    # Verify success run
    run_ok = runs_by_name["lambda_1.000000e-02-split_0"]
    assert run_ok.data.metrics["is_success"] == 1.0
    assert run_ok.data.metrics["loss_final"] == -1.0
    assert run_ok.data.metrics["epoch"] == 1.0
    assert "mmd" in run_ok.data.metrics
    assert "val_ratio" in run_ok.data.metrics
    assert run_ok.data.params["task_id"] == "lambda_1.000000e-02-split_0"
    ok_artifacts = {a.path for a in client.list_artifacts(run_ok.info.run_id)}
    assert {"detection.json", "weights.html"}.issubset(ok_artifacts)

    # Verify failure run
    run_fail = runs_by_name["lambda_1.000000e-01-split_0"]
    assert run_fail.data.metrics["is_success"] == 0.0
    assert run_fail.data.params["task_id"] == "lambda_1.000000e-01-split_0"
# end def


def test_post_process_logger_reg_aggregation_detection_result(tmp_path: Path):
    """Verify PostProcessLoggerHandler logs RegAggregationDetectionResult with heatmap to MLflow."""
    from mlflow.tracking import MlflowClient

    path_mlflow = tmp_path / "mlruns"
    path_mlflow.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"file://{path_mlflow.as_posix()}"

    handler = PostProcessLoggerHandler(
        loggers=["mlflow"],
        logger2config={
            "mlflow": {
                "save_dir": path_mlflow.as_posix(),
                "tracking_uri": tracking_uri,
            }
        },
    )

    detection_result = RegAggregationDetectionResult(
        selected_variables=[0, 1],
        aggregated_scores=[0.85, 0.72, 0.02, 0.01],
        regularization_path_weights=[
            [0.9, 0.8, 0.03, 0.01],
            [0.8, 0.64, 0.01, 0.01],
        ],
        regularization_grid=[0.01, 0.1],
        execution_metadata={
            "execution_time_total_seconds": 3.5,
            "num_tasks_total": 4,
            "num_tasks_successful": 4,
            "threshold": 0.05,
            "selection_strategy": "threshold",
            "weight_transformation": "identity",
            "train_accelerator": "cpu",
            "distributed_mode": "single",
        },
    )

    exp_name = "test_detection_result_exp"
    run_name = "aggregated-threshold-identity-tau_0.05"
    loggers = handler.initialize_logger(run_name=run_name, group_name=exp_name)
    handler.log(loggers=loggers, target_object=detection_result)

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(exp_name)
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.run_name == run_name
    assert run.data.metrics["n_selected_variables"] == 2.0
    assert run.data.metrics["num_tasks_total"] == 4.0
    assert run.data.metrics["num_tasks_successful"] == 4.0
    assert run.data.params["selection_strategy"] == "threshold"
    assert run.data.params["weight_transformation"] == "identity"

    artifacts = {a.path for a in client.list_artifacts(run.info.run_id)}
    assert {"detection.json", "weights.html", "heatmap.html"}.issubset(artifacts)
# end def


def test_end_to_end_reg_aggregation_mlflow_logging(tmp_path: Path):
    """Verify RegAggregationVariableDetector exports all tasks and aggregated result to MLflow."""
    from mlflow.tracking import MlflowClient

    torch.cuda.is_available = lambda: False
    path_mlflow = tmp_path / "mlruns"
    path_mlflow.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"file://{path_mlflow.as_posix()}"

    post_process_handler = PostProcessLoggerHandler(
        loggers=["mlflow"],
        logger2config={
            "mlflow": {
                "save_dir": path_mlflow.as_posix(),
                "tracking_uri": tracking_uri,
            }
        },
    )

    (t_x, t_y), _ = data_generator.test_data_xy_linear(
        dim_size=5, sample_size=40, ratio_dependent_variables=0.2, random_seed=321
    )
    dataset = SimpleDataset(t_x, t_y)

    initial_ard = torch.ones(dataset.get_dimension_flattened())
    kernel = QuadraticKernelGaussianKernel(ard_weights=initial_ard)
    kernel.compute_length_scale_dataset(dataset, batch_size=len(dataset))
    kernel.set_length_scale()
    estimator = QuadraticMmdEstimator(kernel)

    base_params = InterpretableMmdTrainParameters(
        is_use_log=1,
        frequency_epoch_trajectory_record=1,
    )
    pl_config = PytorchLightningDefaultArguments(max_epochs=2, accelerator="cpu")

    exp_name = "test_e2e_reg_agg_mlflow"
    detector = RegAggregationVariableDetector(
        estimator=estimator,
        regularization_grid=[0.01, 0.1],
        pytorch_trainer_config=pl_config,
        base_training_parameter=base_params,
        threshold=0.01,
        subsampling_splits=2,
        subsampling_ratio=0.8,
        train_accelerator="cpu",
        distributed_mode="single",
        post_process_handler=post_process_handler,
        cv_experiment_name=exp_name,
    )

    result = detector.run_detection(training_dataset=dataset)
    assert isinstance(result, RegAggregationDetectionResult)

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(exp_name)
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    # 2 lambdas * 2 splits = 4 task runs + 1 aggregated run
    assert len(runs) == 5

    runs_by_name = {r.info.run_name: r for r in runs}
    agg_run_name = "aggregated-threshold-identity-tau_0.01"
    assert agg_run_name in runs_by_name

    # Verify aggregated run artifacts
    agg_run = runs_by_name[agg_run_name]
    agg_artifacts = {a.path for a in client.list_artifacts(agg_run.info.run_id)}
    assert {"detection.json", "weights.html", "heatmap.html"}.issubset(agg_artifacts)

    # Verify task runs
    task_runs = [r for name, r in runs_by_name.items() if name != agg_run_name]
    assert len(task_runs) == 4
    for tr in task_runs:
        assert tr.info.run_name.startswith("lambda_")
        assert tr.data.metrics["is_success"] == 1.0
        assert "loss" in tr.data.metrics
        assert "mmd" in tr.data.metrics
        task_artifacts = {a.path for a in client.list_artifacts(tr.info.run_id)}
        assert {"detection.json", "weights.html"}.issubset(task_artifacts)
    # end for
# end def
