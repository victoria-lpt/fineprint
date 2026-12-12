"""Feature vector and classifier loading, offline."""

import numpy as np
import pytest
import skops.io as sio
from sklearn.dummy import DummyClassifier

from fineprint import classifier
from fineprint.compare import diff
from fineprint.features import FEATURE_NAMES, features
from fineprint.sources import LocalSource


def test_features_have_fixed_length(base_dir, lora_dir, reupload_dir):
    lora = features(diff(LocalSource(lora_dir), LocalSource(base_dir), judged=False))
    copy = features(diff(LocalSource(reupload_dir), LocalSource(base_dir), judged=False))
    assert lora.shape == copy.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(lora[list(FEATURE_NAMES).index("rank_share")])
    assert copy[list(FEATURE_NAMES).index("identical_files")] == 1.0


def test_shipped_model_matches_features():
    model = classifier.load()
    assert "merge" in model.classes_ and "lora" in model.classes_


def test_model_trained_on_other_features_is_refused(tmp_path):
    path = tmp_path / "old.skops"
    dummy = DummyClassifier().fit(np.zeros((2, 2)), ["a", "b"])
    sio.dump({"model": dummy, "features": ["something_else"]}, path)
    with pytest.raises(ValueError, match="different features"):
        classifier.load(path)


def test_prediction_restricted_to_some_labels(base_dir, lora_dir):
    rep = diff(LocalSource(lora_dir), LocalSource(base_dir), judged=False)
    p = classifier.predict(rep, among={"lora", "merge"})
    assert set(p.probabilities) == {"lora", "merge"}
    assert p.probability == max(p.probabilities.values())
    assert sum(p.probabilities.values()) == pytest.approx(1.0)
