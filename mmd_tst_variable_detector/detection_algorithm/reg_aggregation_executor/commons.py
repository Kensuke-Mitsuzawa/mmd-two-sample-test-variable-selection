import typing as ty
from pydantic import BaseModel, Field, ConfigDict


class RegAggregationAlgorithmParameter(BaseModel):
    """Configuration parameters for the reg_aggregation algorithm."""

    regularization_grid: ty.List[float] = Field(
        ...,
        description="Grid of L1 regularization parameters lambda in ascending order.",
    )
    threshold: float = Field(
        default=0.01,
        gt=0.0,
        description="Selection threshold tau > 0 for aggregated importance scores.",
    )
    selection_strategy: ty.Literal["threshold", "hist_based", "normalized_threshold"] = Field(
        default="threshold",
        description="Variable selection strategy: 'threshold' (raw score > tau), 'hist_based' (histogram valley), or 'normalized_threshold' (normalized score > tau).",
    )
    weight_transformation: ty.Literal["identity", "bounded"] = Field(
        default="identity",
        description="Transformation function rho(t): 'identity' (t) or 'bounded' (t / (1+t)).",
    )
    path_weights: ty.Optional[ty.List[float]] = Field(
        default=None,
        description="Non-negative path weights w_lambda summing to 1.0. Defaults to uniform weights.",
    )
    subsampling_splits: int = Field(
        default=1,
        ge=1,
        description="Number of subsampling splits B. If 1, operates on the full dataset without splitting.",
    )
    subsampling_ratio: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        description="Data fraction to retain per subsample split when subsampling_splits > 1.",
    )
    random_seed: ty.Optional[int] = Field(
        default=42,
        description="Random seed for reproducible subsampling.",
    )
    save_split_weights: bool = Field(
        default=True,
        description="Whether to store individual ARD weights for each subsampling split (shape L x B x d).",
    )
# end class


class RegAggregationTaskRequest(BaseModel):
    """Payload representing an individual regularized optimization task along the path."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_id: str = Field(description="Unique task identifier, e.g., 'lambda_0.010000-split_0'.")
    lambda_val: float = Field(description="L1 regularization parameter lambda.")
    split_index: int = Field(default=0, description="Subsample split index b (0 if no subsampling).")
    estimator: ty.Any = Field(description="Instance of BaseMmdEstimator with ARD product kernel.")
    dataset_train: ty.Any = Field(description="Training dataset containing sample groups X and Y.")
    dataset_validation: ty.Optional[ty.Any] = Field(
        default=None,
        description="Optional validation dataset (defaults to dataset_train if None).",
    )
    training_parameter: ty.Any = Field(description="InterpretableMmdTrainParameters for the learner.")
    pytorch_trainer_config: ty.Any = Field(description="PytorchLightningDefaultArguments configuration.")
# end class


class RegAggregationTaskResult(BaseModel):
    """Result of an individual regularized optimization task."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_id: str = Field(description="Unique task identifier.")
    lambda_val: float = Field(description="L1 regularization parameter lambda used.")
    split_index: int = Field(default=0, description="Split index b.")
    is_success: bool = Field(description="Whether optimization converged without non-recoverable error.")
    trained_ard_weights: ty.List[float] = Field(description="Optimized ARD weight vector a_lambda as a float list.")
    loss_final: float = Field(default=0.0, description="Final training loss value.")
    execution_time_seconds: float = Field(default=0.0, description="Wall-clock execution duration in seconds.")
    execution_time_cpu: float = Field(default=0.0, description="CPU execution duration in seconds.")
    epoch: int = Field(default=0, description="Final training epoch reached.")
    training_parameter: ty.Optional[ty.Any] = Field(
        default=None,
        description="InterpretableMmdTrainParameters used for this task.",
    )
    training_result: ty.Optional[ty.Any] = Field(
        default=None,
        description="InterpretableMmdTrainResult containing epoch trajectories and trained weights.",
    )

    def get_job_id_string(self) -> str:
        """Return unique job identifier string for logger run naming."""
        return self.task_id
    # end def
# end class


class RegAggregationDetectionResult(BaseModel):
    """Final output container for the reg_aggregation algorithm."""

    selected_variables: ty.List[int] = Field(
        description="0-indexed list of variable indices identified where Pi_hat_j > tau."
    )
    aggregated_scores: ty.List[float] = Field(
        description="Length-d vector of aggregated variable importance scores Pi_hat_j."
    )
    regularization_path_weights: ty.List[ty.List[float]] = Field(
        description="Matrix of shape (L, d) containing optimized weights along the regularization path."
    )
    split_path_weights: ty.Optional[ty.List[ty.List[ty.List[float]]]] = Field(
        default=None,
        description="Nested list of shape (L, B, d) storing individual split ARD weights for each lambda and split.",
    )
    regularization_grid: ty.List[float] = Field(
        description="The regularization grid Lambda = {lambda_1, ..., lambda_L} evaluated."
    )
    execution_metadata: ty.Dict[str, ty.Any] = Field(
        default_factory=dict,
        description="Diagnostic statistics (execution time, convergence flags, task results).",
    )
# end class


# Legacy aliases for backward compatibility
PathAggregationAlgorithmParameter = RegAggregationAlgorithmParameter
PathAggregationTaskRequest = RegAggregationTaskRequest
PathAggregationTaskResult = RegAggregationTaskResult
PathAggregationDetectionResult = RegAggregationDetectionResult
