export interface Feature {
  name: string;
  label: string;
  group: string;
  kind: string;
  dtype: string;
  minimum: number;
  maximum: number;
  step: number;
  unit: string | null;
  help_text: string;
  options: { value: number; label: string }[];
  default: null;
}
export interface Threshold {
  value: number;
  operator: ">=";
  score_space: "calibrated_source_probability";
  recall_target: number;
  selection_precision: number;
  selection_recall: number;
  all_positive: boolean;
}
export interface Summary {
  mean: number;
  std: number;
  median: number;
  minimum: number;
  maximum: number;
  frequencies: Record<string, number>;
}
export interface ModelMetrics {
  rows: number;
  recall: number;
  precision: number;
  roc_auc: number;
  average_precision: number;
  f1: number;
  brier_score: number;
  accuracy: number;
  specificity: number;
  log_loss: number;
  positive_fraction: number;
  recall_target_met: boolean;
  confusion_matrix: number[][];
  intervals_95: { recall: number[] | null; precision: number[] | null };
}
export interface Metadata {
  model_version: string;
  schema_version: string;
  schema_sha256: string;
  features: Feature[];
  groups: string[];
  feature_names: string[];
  sample_profile: Record<string, number>;
  threshold: Threshold;
  baselines: {
    partition: string;
    rows: number;
    features: Record<string, Summary>;
  };
  test_metrics: {
    model: ModelMetrics;
    partition: string;
    evaluation_population: string;
  };
  global_importance: {
    feature_names: string[];
    values: number[];
    sample_size: number;
  };
  calibration: {
    method: string;
    source_prior: number;
    target_prior: number | null;
  };
  target: { mapping_status: string; note: string };
  limitations: string[];
  disclaimer: string;
  dataset: string;
  fixture: boolean;
}
export interface Contribution {
  feature: string;
  label: string;
  raw_value: number;
  value: number;
  direction: string;
}
export interface Prediction {
  request_id: string;
  model_version: string;
  prediction: number;
  prediction_label: string;
  base_probability: number;
  probability: number;
  adjusted_probability: number | null;
  adjustment: { reason: string; status: string };
  threshold: Threshold;
  input: Record<string, number>;
  explanation: {
    expected_value: number;
    model_output: number;
    output_space: string;
    units: string;
    contributions: Contribution[];
    top_positive: Contribution[];
    top_negative: Contribution[];
  };
  warnings: string[];
}
export type Answers = Record<string, number | null>;
