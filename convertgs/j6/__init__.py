"""J6 conversion. Importing this package never builds CUDA code or reads a scene."""


def convert(src, cameras, budget=1_000_000):
    """Convert an ordered SH3 tensor dictionary to WSR using training views.

    The inputs are raw logits, log scales, wxyz quaternions and real color SH.
    Camera dictionaries carry a centered pinhole, OpenGL c2w and image paths.
    Returns new tensors with directional SH and both positive scene globals.
    """
    from .pipeline import convert as run

    return run(src, cameras, budget)
