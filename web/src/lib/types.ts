export interface Config {
  name: string;
  dataset: "mnist" | "fashion_mnist";
  hidden_units: number[];
  activation: "relu" | "leaky_relu" | "sigmoid" | "tanh";
  loss: "categorical_cross_entropy" | "binary_cross_entropy" | "mean_squared_error";
  optimizer: "adam" | "sgd_momentum";
  learning_rate: number;
  lr_schedule: "cosine" | "step" | "constant";
  batch_size: number;
  epochs: number;
  early_stopping_patience: number;
  dropout_rate: number;
  l2_lambda: number;
  clip_norm: number;
  augmentation: boolean;
  seed: number;
}

export interface Score {
  loss: number;
  accuracy: number;
}

export interface Epoch {
  epoch: number;
  train_loss: number;
  train_accuracy: number;
  val_loss: number;
  val_accuracy: number;
  learning_rate: number;
  grad_norm: number;
  clipped_share: number;
  seconds: number;
}

export interface Summary {
  id: string;
  created_at: string;
  config: Config;
  pretrained: boolean;
  epochs: number;
  best_epoch: number;
  seconds: number;
  parameters: number;
  train: Score;
  val: Score;
  test: Score;
  gap: number;
}

export interface Landscape {
  xs: number[];
  ys: number[];
  losses: number[][];
  path: [number, number][];
  explained: number;
}

export interface Layer {
  name: string;
  inputs: number;
  units: number;
  parameters: number;
  initial_std: number;
  weight_std: number;
  histogram_edges: number[];
  histogram: number[];
  relative_gradient: number;
  mean_activation: number | null;
  dead_units: number | null;
}

export interface Mistake {
  pixels: string;
  truth: number;
  predicted: number;
  confidence: number;
}

export interface Run {
  id: string;
  created_at: string;
  config: Config;
  epochs: Epoch[];
  best_epoch: number;
  early_stopped: boolean;
  cancelled: boolean;
  seconds: number;
  samples_per_second: number;
  parameters: number;
  train: Score;
  val: Score;
  test: Score;
  macro_f1: number;
  labels: string[];
  classes: { label: string; precision: number; recall: number; f1: number; support: number }[];
  confusion: number[][];
  mistakes: Mistake[];
  layers: Layer[];
  landscape: Landscape;
}

export interface Job {
  status: "idle" | "running" | "done" | "failed";
  stage: string;
  config: Config | null;
  epochs: Epoch[];
  run_id: string | null;
  problem: string | null;
  stopping: boolean;
}

export interface Prediction {
  probabilities: number[];
  labels: string[];
  predicted: number;
  pixels: number[];
  influence: number[];
  hidden: number[][];
}
