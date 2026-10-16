"""Feature recipes that travel inside anomaly bundles as ``features.py``.

Each recipe is named in the bundle manifest (``io.features``). The export cell copies the matching
file into the bundle, so the runtime computes the features the classifier was trained on.
"""

RECIPES = {"pose-window-v3": "pose_window_v3.py"}
