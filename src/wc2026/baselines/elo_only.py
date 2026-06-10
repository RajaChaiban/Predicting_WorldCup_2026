from wc2026.models.classifiers import train_logreg


def train_baseline1(X, y, sample_weight=None):
    """Baseline 1: Elo-diff-only multinomial LR. The bar every full model must beat."""
    return train_logreg(X[["elo_diff"]], y, sample_weight=sample_weight)
