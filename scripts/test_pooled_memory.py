"""Compare the RAM-saving path to NumPy and NiMARE on small inputs."""

import numpy as np
from pooled_memory import absolute_quantile, PooledSubtraction, ALESubtraction
from nimare.utils import get_template
from nilearn.maskers import NiftiMasker


def test_threshold():
    for dtype in (np.float32, np.float64):
        for n in [35, 1000, 1001, 13210]:
            x = np.random.default_rng(0).normal(size=(n, 17)).astype(dtype)
            v = absolute_quantile(x, 0.999)
            assert v == np.quantile(abs(x), 0.999), (v, np.quantile(abs(x), 0.999))


def test_nulls():
    m = NiftiMasker(mask_img=get_template("ale_2mm", mask="brain")).fit()
    x = (
        np.random.default_rng(12)
        .normal(size=(36, int(m.mask_img_.get_fdata().sum())))
        .astype("float32")
    )
    x[0, 20000:20500] = 8
    x[0, 20500:21000] = -7
    x[5] = 0
    models = [ALESubtraction(), PooledSubtraction()]
    for model in models:
        model.masker = m
    a, b = [model._compute_cluster_nulls(x, 0.001, len(x)) for model in models]
    for v, w in zip(a, b):
        np.testing.assert_array_equal(v, w)


if __name__ == "__main__":
    test_threshold()
    test_nulls()
    print("OK")
