"""Score probe features with a pickled scikit-learn model, in whatever environment runs this file.

This file imports only NumPy, joblib and scikit-learn, so it can run in a throwaway virtual
environment that has the scikit-learn version the model was trained with (1.6.1 for the v2 fall
model). ``wrap_v2_fall.py`` compares these reference probabilities with the ones the platform's
scikit-learn produces after conversion::

    python scripts/module1/sklearn_reference.py MODEL.joblib PROBES.npz OUT.npz
"""

from __future__ import annotations

import sys

import joblib
import numpy as np
import sklearn


def main(model_path: str, probes_path: str, out_path: str) -> None:
    model = joblib.load(model_path)
    X = np.load(probes_path)["X"]
    p = model.predict_proba(X)[:, 1]
    np.savez(out_path, p=p, sklearn_version=np.array(sklearn.__version__))
    print(f"scored {len(X)} probes with scikit-learn {sklearn.__version__} -> {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
