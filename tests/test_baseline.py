import numpy as np
import pytest

from embedding_drift_watch.baseline import BaselineStore
from embedding_drift_watch.exceptions import BaselineError


def test_length_mismatch_raises():
    with pytest.raises(BaselineError):
        BaselineStore(["a", "b"], np.zeros((1, 4)), [])
