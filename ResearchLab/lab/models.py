"""Controlled comparisons on the bundled UCI handwritten digits."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


def shift(x, direction):
    images = x.reshape(-1, 8, 8)
    moved = np.roll(images, direction, axis=2)
    moved[:, :, 0 if direction == 1 else -1] = 0
    return moved.reshape(-1, 64)


def evaluate(seed):
    x, y = load_digits(return_X_y=True)
    a, b, u, v = train_test_split(x / 16, y, stratify=y, random_state=seed)
    train, val, labels, _ = train_test_split(a, u, stratify=u, random_state=seed)
    model = RandomForestClassifier(n_estimators=50, random_state=seed).fit(train, labels)
    threshold = np.quantile(model.predict_proba(val).max(axis=1), .20)
    keep = model.predict_proba(b).max(axis=1) >= threshold
    selective = dict(all=model.score(b, v), accepted=model.score(b[keep], v[keep]),
                     coverage=keep.mean(), rejected=int(sum(~keep)))
    aug = RandomForestClassifier(n_estimators=50, random_state=seed).fit(
        np.vstack([train, shift(train, 1), shift(train, -1)]), np.tile(labels, 3))
    moved = shift(b, 1)
    vision = dict(clean=model.score(b, v), shifted=model.score(moved, v),
                  augmented_shift=aug.score(moved, v), augmented_clean=aug.score(b, v))
    centers = np.stack([train[labels == i].mean(axis=0) for i in range(10)])
    def accuracy(points, targets):
        return KNeighborsClassifier(1, algorithm="kd_tree").fit(points, targets).score(b, v)
    edge = dict(full=accuracy(train, labels), prototypes=accuracy(centers, np.arange(10)),
                full_bytes=train.nbytes, prototype_bytes=centers.nbytes)
    return selective, vision, edge
