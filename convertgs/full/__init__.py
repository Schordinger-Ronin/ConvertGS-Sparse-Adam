"""Full-resolution Adam control for equal-step and equal-time comparisons."""


def evolve(g, cs, ims, k, seed=0):
    """Return a fresh WSR dictionary after k full-resolution training views."""
    from .optimizer import evolve as run

    return run(g, cs, ims, k, seed)
