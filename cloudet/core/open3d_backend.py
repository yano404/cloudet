"""Load Open3D for operations that need its geometry routines."""


def load_open3d():
    """Load the optional backend without slowing down other operations."""
    import open3d

    return open3d
