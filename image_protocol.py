"""Illustrative six-policy extension of the CIFAR-10 example.

This separate script uses 10,000 eight-dimensional embeddings. The plots in
Figures 4 and 5 of arXiv:2510.17085v2 come from the synthetic two-dimensional
example in the third code cell of notebooks/image_data_exp.ipynb.

Usage: python image_protocol.py features.npz > runs.csv
"""
import csv
import sys
import numpy as np


from scipy.spatial import ConvexHull


def hull_score(labels, features):
    centroids = np.stack([features[labels == k].mean(axis=0) for k in np.unique(labels)])
    dimension = features.shape[1]
    if len(centroids) <= dimension or np.linalg.matrix_rank(centroids - centroids[0]) < dimension:
        return 0.0
    return float(ConvexHull(centroids).volume)


def policies(x, y, rng):
    d = 10
    i = np.arange(d)
    eye = np.eye(d)
    up, down = eye[np.minimum(i+1, d-1)], eye[np.maximum(i-1, 0)]
    # Image analogue of row similarity using empirical class centroids.
    means = np.stack([y[x == k].mean(axis=0) for k in i])
    norms = np.linalg.norm(means, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cosine similarity requires nonzero class means")
    means /= norms
    sim = means @ means.T
    np.fill_diagonal(sim, -np.inf)
    delta = i[None, :] - i[:, None]
    dist = np.minimum(abs(delta), d-abs(delta))
    alpha = .2 + 6*eye + np.exp(-dist) + .4*np.exp(.5*delta) + .6*(i == 0)
    return {
        "uniform": np.full((d, d), 1/d),
        "asymmetric": .85*up + .15*(1-eye)/(d-1),
        "row_similarity": eye[sim.argmax(axis=1)],
        "merge": eye[np.where(i == 1, 0, i)],
        "group": (up + down)/2,
        "mixed": np.stack([rng.dirichlet(row) for row in alpha]),
    }


def run(x, y, seed=0):
    x, y = np.asarray(x), np.asarray(y, dtype=float)
    if (x.shape != (10000,) or y.shape != (10000, 8)
            or not np.issubdtype(x.dtype, np.integer)
            or not np.array_equal(np.unique(x), np.arange(10))
            or not np.isfinite(y).all()):
        raise ValueError("Expected 10,000 labels 0..9 and finite 8D features")
    x = x.astype(int)
    rng = np.random.default_rng(seed)
    scaled = 10.0 * y
    for name, matrix in policies(x, y, rng).items():
        cdf = matrix.cumsum(axis=1)[x]
        cdf[:, -1] = 1.
        for step in range(11):
            p = step * .04
            for trial in range(100):
                z = (rng.random((len(x), 1)) >= cdf).sum(axis=1)
                reports = np.where(rng.random(len(x)) < p, z, x)
                score = hull_score(reports, scaled)
                yield (name, p, trial, score, np.count_nonzero(x != reports),
                       np.linalg.norm(x - reports))


if __name__ == "__main__":
    with np.load(sys.argv[1], allow_pickle=False) as data:
        writer = csv.writer(sys.stdout)
        writer.writerow(["policy", "p", "trial", "score", "hamming", "l2"])
        writer.writerows(run(data["X"], data["Y"]))
