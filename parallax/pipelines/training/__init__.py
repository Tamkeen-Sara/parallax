"""Training pipeline: Kaggle or local training that ends in a validated model bundle.

Typical use in a Kaggle notebook::

    from parallax.pipelines.training import load_config_text, train
    bundle_zip = train(load_config_text(CONFIG_YAML))

Importing this package does not import torch. The trainers import it when they run.
"""

from parallax.pipelines.training.common import TrainResult
from parallax.pipelines.training.config import TrainConfig, load_config, load_config_text
from parallax.pipelines.training.runner import record_training_run, run_training, train

__all__ = ["TrainConfig", "TrainResult", "load_config", "load_config_text", "record_training_run", "run_training", "train"]
