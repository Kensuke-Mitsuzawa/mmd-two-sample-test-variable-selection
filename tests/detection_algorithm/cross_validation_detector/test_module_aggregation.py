import numpy as np
import torch
from tempfile import mkdtemp
from pathlib import Path

from mmd_tst_variable_detector.detection_algorithm.cross_validation_detector.module_aggregation import PostAggregatorMmdAGG
from mmd_tst_variable_detector.detection_algorithm.cross_validation_detector.commons import (
    CrossValidationTrainParameters,
    SubEstimatorResultContainer,
    AggregationKey,
    InterpretableMmdTrainParameters,
    InterpretableMmdTrainResult,
    RegularizationParameter,
    DistributedComputingParameter,
    CrossValidationAlgorithmParameter
)
from mmd_tst_variable_detector.detection_algorithm.commons import (
    TrainingStatistics,
    TrajectoryRecord)
from mmd_tst_variable_detector.utils.post_process_logger import PostProcessLoggerHandler



def test_module_aggregation():
    n_estimators = 10
    np_random_gen = np.random.default_rng(0)
    seq_random_seed_sequence = [np_random_gen.integers(0, 1000) for __i in range(n_estimators)]
    
    temp_dir = Path(mkdtemp())
    
    seq_sub_estimator_result = [
        SubEstimatorResultContainer(
            job_id=AggregationKey(
                approach_regularization_parameter='fixed_range', 
                trial_id_cross_validation=__i, 
                job_id=__i,
                regularization=RegularizationParameter(0.1, 0.0)),
            training_result=InterpretableMmdTrainResult(
                ard_weights_kernel_k=torch.from_numpy(np.random.default_rng(__random_seed_val).uniform(0, 1, (10,))),
                mmd_estimator={},
                training_stats=TrainingStatistics(
                    global_step=1000,
                    nan_frequency=0,
                    nan_ratio=0.0),
                trajectory_record_training=[TrajectoryRecord(epoch=1000, mmd=0.1, var=0.1, ratio=0.1, loss=0.1)],
                trajectory_record_validation=[TrajectoryRecord(epoch=1000, mmd=0.1, var=0.1, ratio=0.1, loss=0.1)],
                training_parameter=InterpretableMmdTrainParameters(),
                training_configurations=None),
            training_parameter=InterpretableMmdTrainParameters(),
            p_value_selected=np.random.default_rng(__random_seed_val).uniform(0, 1),
            variable_detected=[1,2,3],
            ard_weight_selected_binary=None,
            execution_time_wallclock=np.random.default_rng(__random_seed_val).uniform(0, 10),
            execution_time_cpu=np.random.default_rng(__random_seed_val).uniform(0, 10),
            epoch=1000)
        for __i, __random_seed_val in enumerate(seq_random_seed_sequence)
    ]
    
    cv_param = CrossValidationTrainParameters(
        algorithm_parameter=CrossValidationAlgorithmParameter(
            is_attempt_all_weighting=True,
            pre_filtering_trained_estimator='ranking_top_ratio'),
        base_training_parameter=InterpretableMmdTrainParameters(),
        distributed_parameter=DistributedComputingParameter()
    )

    post_log_handler = PostProcessLoggerHandler(
        loggers=['mlflow'],
        logger2config={"mlflow": { "save_dir": temp_dir.as_posix(), "tracking_uri": f"file://{temp_dir.as_posix()}" }}
    )
    
    post_aggregator = PostAggregatorMmdAGG(
        training_parameter=cv_param,
        post_process_handler=post_log_handler,
    )
    cv_aggregated, seq_agg_containers = post_aggregator.fit_transform(seq_sub_estimator_result)
    
    assert cv_aggregated is not None
    assert seq_agg_containers is not None


def _make_sub_estimator(
    job_idx: int,
    lambda_1: float,
    ard_weights: torch.Tensor,
    val_ratio: float = 0.5,
    p_value: float = 0.01,
) -> SubEstimatorResultContainer:
    return SubEstimatorResultContainer(
        job_id=AggregationKey(
            approach_regularization_parameter='fixed_range',
            trial_id_cross_validation=job_idx,
            job_id=job_idx,
            regularization=RegularizationParameter(lambda_1, 0.0),
        ),
        training_result=InterpretableMmdTrainResult(
            ard_weights_kernel_k=ard_weights,
            mmd_estimator={},
            training_stats=TrainingStatistics(global_step=10, nan_frequency=0, nan_ratio=0.0),
            trajectory_record_training=[TrajectoryRecord(epoch=10, mmd=0.1, var=0.1, ratio=0.5, loss=0.1)],
            trajectory_record_validation=[TrajectoryRecord(epoch=10, mmd=0.1, var=0.1, ratio=val_ratio, loss=0.1)],
            training_parameter=InterpretableMmdTrainParameters(),
            training_configurations=None,
        ),
        training_parameter=InterpretableMmdTrainParameters(),
        p_value_selected=p_value,
        variable_detected=[0, 1],
        ard_weight_selected_binary=None,
        execution_time_wallclock=1.0,
        execution_time_cpu=1.0,
        epoch=10,
    )
# end def


def test_module_aggregation_excludes_partial_nan_ard_weights():
    """Sub-learners with NaN ARD weights within a lambda are excluded without poisoning aggregation."""
    valid_weights = torch.tensor([0.9, 0.85, 0.01, 0.02, 0.01, 0.02, 0.01, 0.02, 0.01, 0.02])
    nan_weights = torch.tensor([0.9, float('nan'), 0.01, 0.02, 0.01, 0.02, 0.01, 0.02, 0.01, 0.02])

    seq_results = [
        _make_sub_estimator(0, 0.1, valid_weights),
        _make_sub_estimator(1, 0.1, nan_weights),
        _make_sub_estimator(2, 0.1, valid_weights),
    ]

    cv_param = CrossValidationTrainParameters(
        algorithm_parameter=CrossValidationAlgorithmParameter(
            is_attempt_all_weighting=False,
            pre_filtering_trained_estimator='off',
        ),
        base_training_parameter=InterpretableMmdTrainParameters(),
        distributed_parameter=DistributedComputingParameter(),
    )
    post_aggregator = PostAggregatorMmdAGG(training_parameter=cv_param)
    cv_aggregated, _ = post_aggregator.fit_transform(seq_results)

    assert cv_aggregated.stability_score_matrix is not None
    assert cv_aggregated.array_s_hat is not None
    assert torch.isfinite(cv_aggregated.stability_score_matrix).all()
    assert torch.isfinite(cv_aggregated.array_s_hat).all()
    assert len(cv_aggregated.stable_s_hat) > 0
# end def


def test_module_aggregation_excludes_entire_nan_lambda():
    """A lambda whose sub-learners all produce NaN ARD weights is excluded while valid lambdas succeed."""
    valid_weights = torch.tensor([0.95, 0.90, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
    nan_weights = torch.full((10,), float('nan'))

    seq_results = [
        _make_sub_estimator(0, 0.01, nan_weights),
        _make_sub_estimator(1, 0.01, nan_weights),
        _make_sub_estimator(2, 0.1, valid_weights),
        _make_sub_estimator(3, 0.1, valid_weights),
    ]

    cv_param = CrossValidationTrainParameters(
        algorithm_parameter=CrossValidationAlgorithmParameter(
            is_attempt_all_weighting=False,
            pre_filtering_trained_estimator='ranking_top_ratio',
            pre_filtering_parameter=1.0,
        ),
        base_training_parameter=InterpretableMmdTrainParameters(),
        distributed_parameter=DistributedComputingParameter(),
    )
    post_aggregator = PostAggregatorMmdAGG(training_parameter=cv_param)
    cv_aggregated, _ = post_aggregator.fit_transform(seq_results)

    assert cv_aggregated.stability_score_matrix is not None
    assert cv_aggregated.stability_score_matrix.shape == (1, 10)
    assert cv_aggregated.lambda_labels == [str(RegularizationParameter(0.1, 0.0))]
    assert cv_aggregated.array_s_hat is not None
    assert torch.isfinite(cv_aggregated.array_s_hat).all()
    assert len(cv_aggregated.stable_s_hat) > 0
# end def


def test_module_aggregation_all_nan_returns_empty():
    """When all sub-learners contain NaN ARD weights, return an empty aggregated result."""
    nan_weights = torch.full((10,), float('nan'))
    seq_results = [
        _make_sub_estimator(0, 0.01, nan_weights),
        _make_sub_estimator(1, 0.1, nan_weights),
    ]

    cv_param = CrossValidationTrainParameters(
        algorithm_parameter=CrossValidationAlgorithmParameter(
            is_attempt_all_weighting=False,
            pre_filtering_trained_estimator='off',
        ),
        base_training_parameter=InterpretableMmdTrainParameters(),
        distributed_parameter=DistributedComputingParameter(),
    )
    post_aggregator = PostAggregatorMmdAGG(training_parameter=cv_param)
    cv_aggregated, _ = post_aggregator.fit_transform(seq_results)

    assert cv_aggregated.stable_s_hat == []
    assert cv_aggregated.array_s_hat is None
    assert cv_aggregated.stability_score_matrix is None
# end def


def test_module_aggregation_handles_zero_weights_and_nan_val_ratio():
    """All-zero ARD weights and NaN validation ratio do not introduce NaN into aggregation."""
    valid_weights = torch.tensor([0.95, 0.90, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
    zero_weights = torch.zeros(10)

    seq_results = [
        _make_sub_estimator(0, 0.1, valid_weights, val_ratio=float('nan')),
        _make_sub_estimator(1, 0.1, zero_weights, val_ratio=0.5),
    ]

    cv_param = CrossValidationTrainParameters(
        algorithm_parameter=CrossValidationAlgorithmParameter(
            is_attempt_all_weighting=False,
            pre_filtering_trained_estimator='ranking_top_ratio',
            pre_filtering_parameter=1.0,
        ),
        base_training_parameter=InterpretableMmdTrainParameters(),
        distributed_parameter=DistributedComputingParameter(),
    )
    post_aggregator = PostAggregatorMmdAGG(training_parameter=cv_param)
    cv_aggregated, _ = post_aggregator.fit_transform(seq_results)

    assert cv_aggregated.stability_score_matrix is not None
    assert cv_aggregated.array_s_hat is not None
    assert torch.isfinite(cv_aggregated.stability_score_matrix).all()
    assert torch.isfinite(cv_aggregated.array_s_hat).all()
# end def
    
