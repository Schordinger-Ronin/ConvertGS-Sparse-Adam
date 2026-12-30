"""WSR sparse Adam, with independent sampling rotations for each training camera."""


def evolve(g, cs, ims, k, stride=2, seed=0):
    """Run k updates from g without mutating it. See optimizer.py for the CUDA ABI."""
    from .optimizer import evolve as run

    return run(g, cs, ims, k, stride, seed)
