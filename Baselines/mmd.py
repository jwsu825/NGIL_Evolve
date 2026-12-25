import torch

# exp(-a * ||x - y||^2) summed over these a (Eq. 4 of the paper)
BANDWIDTHS = (1.0, 0.1, 0.01)


def pairwise_distances(x, y):
    """Squared Euclidean distance between every row of x and every row of y."""
    dist = (x ** 2).sum(1).view(-1, 1) + (y ** 2).sum(1).view(1, -1) - 2.0 * torch.mm(x, y.t())
    return dist.clamp(min=0.0)


def kernel(x, y):
    dist = pairwise_distances(x, y)
    return sum(torch.exp(-a * dist) for a in BANDWIDTHS)


def MMD(x, y):
    """Empirical squared maximum mean discrepancy between the samples x and y (Eq. 4)."""
    return kernel(x, x).mean() - 2 * kernel(x, y).mean() + kernel(y, y).mean()
