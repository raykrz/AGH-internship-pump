"""Window summary features built from the v1 log-mel arrays (N, 61, 40), layout (time, mel). See PLAN.md, Iteration 2."""
import numpy as np


def meanstd(X):
    """v1 / E1: per-band mean and std over time -> (N, 80)."""
    return np.concatenate([X.mean(axis=1), X.std(axis=1)], axis=1)


def frame_level(X):
    """Broadband level of each frame (mean over the 40 bands, in dB) -> (N, 61)."""
    return X.mean(axis=2)


def centred(X):
    """Each frame minus its own level: spectral shape only, blind to an overall gain change."""
    return X - X.mean(axis=2, keepdims=True)


def shape_meanstd(X):
    """E2: meanstd of the centred windows -> (N, 80)."""
    return meanstd(centred(X))


def shape_level(X):
    """E3: E2 plus the mean and std over time of the frame level -> (N, 82)."""
    lv = frame_level(X)
    return np.concatenate([shape_meanstd(X), lv.mean(axis=1, keepdims=True), lv.std(axis=1, keepdims=True)], axis=1)


FEATURES = {"v1": meanstd, "E2": shape_meanstd, "E3": shape_level}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 61, 40)).astype(np.float32)
    assert meanstd(X).shape == (5, 80) and shape_meanstd(X).shape == (5, 80) and shape_level(X).shape == (5, 82)
    # a constant gain change (+6 dB on every band) leaves the shape features unchanged and moves only the level
    assert np.allclose(shape_meanstd(X + 6), shape_meanstd(X), atol=1e-5)
    assert np.allclose(shape_level(X + 6)[:, 80], shape_level(X)[:, 80] + 6, atol=1e-5)
    print("features ok")
