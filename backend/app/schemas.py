from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, create_model

from ml.feature_spec import FEATURES


def real_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Use a JSON number; booleans and numeric strings are not accepted.")
    return value


def make_request_model():
    fields = {}
    for f in FEATURES:
        kind = int if f["dtype"] == "integer" else float
        annotation = Annotated[kind, BeforeValidator(real_number)]
        fields[f["name"]] = (
            annotation,
            Field(
                ...,
                strict=True,
                ge=f["minimum"],
                le=f["maximum"],
                description=f["help_text"],
                title=f["label"],
            ),
        )
    return create_model(
        "PredictionRequest", __config__=ConfigDict(extra="forbid", allow_inf_nan=False), **fields
    )


PredictionRequest = make_request_model()


class Threshold(BaseModel):
    value: float = Field(ge=0, le=1)
    operator: Literal[">="]
    score_space: Literal["calibrated_source_probability"]
    recall_target: float = Field(gt=0, le=1)
    selection_precision: float
    selection_recall: float
    selection_partition: Literal["threshold"]
    all_positive: bool


class Contribution(BaseModel):
    feature: str
    label: str
    raw_value: float
    value: float
    direction: Literal["increases", "decreases", "neutral"]


class Explanation(BaseModel):
    explained_model: Literal["uncalibrated_random_forest"]
    output_space: Literal["base_probability"]
    units: Literal["probability_points"]
    expected_value: float
    model_output: float
    contributions: list[Contribution]
    top_positive: list[Contribution]
    top_negative: list[Contribution]
    additivity_residual: float


class Adjustment(BaseModel):
    status: Literal["unavailable"]
    reason: str
    source_prior: float
    target_prior: None = None
    reference: None = None


class PredictionResponse(BaseModel):
    request_id: str
    model_version: str
    prediction: Literal[0, 1]
    prediction_label: str
    base_probability: float = Field(ge=0, le=1)
    probability: float = Field(ge=0, le=1)
    adjusted_probability: None = None
    adjustment: Adjustment
    threshold: Threshold
    input: dict[str, int | float]
    explanation: Explanation
    warnings: list[str]


class FeatureOption(BaseModel):
    value: int
    label: str


class Feature(BaseModel):
    name: str
    label: str
    group: str
    kind: str
    minimum: float
    maximum: float
    help_text: str
    source_variable: str
    options: list[FeatureOption]
    unit: str | None
    step: float
    required: bool
    default: None
    dtype: str
    position: int
    source_url: str


class MetadataResponse(BaseModel):
    model_version: str
    schema_version: str
    schema_sha256: str
    features: list[Feature]
    feature_names: list[str]
    groups: list[str]
    sample_profile: dict[str, int | float]
    threshold: Threshold
    baselines: dict[str, Any]
    global_importance: dict[str, Any]
    test_metrics: dict[str, Any]
    calibration: dict[str, Any]
    target: dict[str, Any]
    limitations: list[str]
    disclaimer: str
    dataset: str
    fixture: bool


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service_version: str
    artifacts_loaded: bool


class VersionResponse(BaseModel):
    service_version: str
    model_version: str
    created_at: str
    schema_sha256: str
    target: dict[str, Any]
    evaluation: dict[str, Any]
