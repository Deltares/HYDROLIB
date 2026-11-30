"""Gridgeom-based 2D meshing and 1D2D links (deprecated: use meshkernel).

.. deprecated::
    Gridgeom needs a DLL that is not freely available, and meshkernel now covers
    all of its functionality. Use the functions in ``hydrolib.dhydamo.geometry.mesh``.
"""

import warnings

warnings.warn(
    "hydrolib.dhydamo.geometry.gridgeom and mesh2d_gridgeom are deprecated and will be "
    "removed in a future release. Use the meshkernel functions in "
    "hydrolib.dhydamo.geometry.mesh instead.",
    FutureWarning,
    stacklevel=2,
)
