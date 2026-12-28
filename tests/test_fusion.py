import numpy as np
import pytest
from affine import Affine
from scipy.ndimage import gaussian_filter

from uavfusion import fusion as f


def test_block_average_ignores_invalid_pixels():
    a = np.array([[1.0, 99.0], [3.0, 2.0]])
    mean, cover = f.block_average(a, a < 50, 2)
    assert mean[0, 0] == 2.0 and cover[0, 0] == 0.75


def test_blur_keeps_a_flat_field_flat_despite_gaps():
    cover = np.ones((40, 40))
    cover[10:20, 5:15] = 0
    out, weight = f.blur(np.full((40, 40), 0.3), cover, 3)
    np.testing.assert_allclose(out[weight > 0.01], 0.3)


@pytest.mark.parametrize("true_shift", [(0.0, 0.0), (3.0, -2.0), (-4.5, 1.5)])
def test_known_subpixel_shift_is_recovered(true_shift):
    rng = np.random.default_rng(0)
    truth = gaussian_filter(rng.normal(size=(400, 400)), 12) * 20
    t = Affine(0.5, 0, 1000, 0, -0.5, 5000)
    xs, ys = (c.ravel() for c in f.pixel_centres(Affine(10, 0, 1030, 0, -10, 4970), (14, 14)))
    # Satellite sees the true ground; the UAV map is displaced by -true_shift.
    target = f.sample(truth, t, xs, ys)
    uav = t
    uav = Affine.translation(-true_shift[0], -true_shift[1]) @ uav
    offsets = np.arange(-6, 6.01, 0.5)
    found = f.best_shift(f.shift_scores(truth, uav, target, xs, ys, offsets), offsets)
    assert found == pytest.approx(true_shift, abs=0.01)


def test_blocked_cv_is_exact_for_a_linear_relation():
    x = np.linspace(0, 1, 40)
    pred = f.blocked_cv(x, 1.2 * x - 0.05, np.repeat(np.arange(4), 10))
    np.testing.assert_allclose(pred, 1.2 * x - 0.05)


def test_bootstrap_shift_brackets_the_truth():
    truth = gaussian_filter(np.random.default_rng(1).normal(size=(400, 400)), 12) * 20
    t = Affine(0.5, 0, 1000, 0, -0.5, 5000)
    xs, ys = (c.ravel() for c in f.pixel_centres(Affine(10, 0, 1030, 0, -10, 4970), (14, 14)))
    target = f.sample(truth, t, xs, ys, (2.0, -1.0))
    offsets = np.arange(-4, 4.01, 0.5)
    boot = f.bootstrap_shift([truth], t, [target], xs, ys, (ys // 40).astype(int), offsets, n=50)
    np.testing.assert_allclose(boot, np.tile([2.0, -1.0], (50, 1)))
