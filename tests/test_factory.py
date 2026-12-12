"""Every synthetic-derivative recipe runs end to end on a tiny base."""

import numpy as np
import pytest

from fineprint.compare import diff
from fineprint.features import features
from fineprint.sources import LocalSource
from tests.conftest import N_LAYERS, base_tensors, save
from training.build_dataset import write_variant
from training.factory import RECIPES, Base


@pytest.mark.parametrize("label", sorted(RECIPES))
def test_recipe(label, tmp_path):
    t = base_tensors()
    base_file = save(tmp_path / "base", t, dtype="BF16") / "model.safetensors"
    v = RECIPES[label](Base(t, N_LAYERS, 32), np.random.default_rng(0))
    assert v.label == label
    (tmp_path / "v").mkdir()
    model_dir, base_dir = write_variant(v, base_file, tmp_path / "v")
    rep = diff(LocalSource(model_dir), LocalSource(base_dir), judged=False)
    assert features(rep).shape[0] > 0
    assert rep.reupload.identical == (label == "exact_copy")
