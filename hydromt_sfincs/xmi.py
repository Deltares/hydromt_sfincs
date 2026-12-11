"""SFINCS XMI (Basic Model Interface) wrapper.

Provides SfincsXmi (extends xmipy.XmiWrapper) for higher-level access to
the SFINCS shared library: domain arrays, bed level updates and external
fluxes (``qext``) during a run.

This module needs the optional dependency ``xmipy`` and is therefore not
imported with ``hydromt_sfincs``. Import it explicitly::

    from hydromt_sfincs.xmi import SfincsXmi
"""

import pathlib as pl
from ctypes import POINTER, byref, c_char_p, c_double, c_int, c_void_p

import numpy as np
from scipy.interpolate import RegularGridInterpolator

try:
    from xmipy import XmiWrapper
except ImportError as err:
    raise ImportError(
        "xmipy is required to use hydromt_sfincs.xmi. Install it with "
        "'pip install xmipy' or 'pip install hydromt_sfincs[xmi]'."
    ) from err


class SfincsXmi(XmiWrapper):
    """SFINCS XMI (Basic Model Interface) wrapper.

    Extends :class:`xmipy.XmiWrapper` to provide higher-level access to
    the SFINCS shared library, including domain retrieval, bed level
    updates, external fluxes (``qext``) and cell-index/area queries.

    Parameters
    ----------
    dll_path : str or pathlib.Path
        Path to the SFINCS shared library (``sfincs.dll`` / ``sfincs.so``).
    working_directory : str
        Working directory for the SFINCS instance.
    """

    def __init__(self, dll_path, working_directory: str) -> None:
        # if dll_path is a string, convert it to a pathlib.Path object
        if isinstance(dll_path, str):
            dll_path = pl.Path(dll_path)
        super().__init__(dll_path, working_directory=working_directory)

    def get_var_shape(self, name: str) -> np.ndarray:
        """Return the shape of a model variable.

        Overrides :meth:`xmipy.XmiWrapper.get_var_shape`, which passes a
        buffer of ``rank`` integers.  The SFINCS BMI writes a shape of six
        integers, so that buffer is too small and memory next to it would be
        overwritten.  Here the buffer always has room for six integers.
        ``get_value_ptr`` also uses this method.

        Parameters
        ----------
        name : str
            Name of the variable.

        Returns
        -------
        numpy.ndarray
            Shape of the variable (int32), one value per dimension.
        """
        rank = self.get_var_rank(name)
        array = np.zeros(max(rank, 6), dtype=np.int32)
        self._execute_function(
            self.lib.get_var_shape,
            c_char_p(name.encode()),
            c_void_p(array.ctypes.data),
        )
        return array[:rank].copy()

    def get_domain(self) -> None:
        """Retrieve the SFINCS domain arrays (coordinates, water levels, bed levels).

        For subgrid runs ``self.subgrid_z_zmin`` is populated (live pointer
        into the kernel's subgrid minimum-bed array) and ``self.subgrid`` is
        set to ``True``; for non-subgrid runs ``self.zb`` is populated and
        ``self.subgrid`` is ``False``.

        Returns
        -------
        None
        """
        self.get_xz_yz()
        self.get_zs()
        # Detect subgrid vs non-subgrid by checking which bed-level array the
        # kernel exposes with a non-zero shape.  In subgrid mode `zb` is not
        # allocated; in non-subgrid mode `subgrid_z_zmin` is not allocated.
        self.subgrid = False
        try:
            zmin_shape = self.get_var_shape("subgrid_z_zmin")
            if zmin_shape is not None and int(zmin_shape[0]) > 0:
                self.get_subgrid_z_zmin()
                self.subgrid = True
        except Exception:
            self.subgrid = False
        if self.subgrid:
            # In subgrid mode there is no `zb` array; expose
            # `subgrid_z_zmin` under the `zb` name as well so external
            # scripts can read "the bed level" without branching on mode.
            self.zb = self.subgrid_z_zmin
        else:
            self.get_zb()
        self.get_qext()

    def reset_qext(self) -> None:
        """Reset all external flux values to zero.

        Returns
        -------
        None
        """
        self.qext[:] = 0.0

    def read(self) -> None:
        """No-op placeholder required by the BMI interface.

        Returns
        -------
        None
        """

    def write(self) -> None:
        """No-op placeholder required by the BMI interface.

        Returns
        -------
        None
        """

    def find_cell(self, x: float, y: float) -> int:
        """Find the index of the cell that contains the point (x, y).

        Parameters
        ----------
        x : float
            X-coordinate of the query point.
        y : float
            Y-coordinate of the query point.

        Returns
        -------
        int
            Zero-based cell index.
        """
        indx = self.get_sfincs_cell_index(x, y)
        return indx

    def find_cell_area(self, index: int) -> float:
        """Find the area of the cell with the given index.

        Parameters
        ----------
        index : int
            Zero-based cell index.

        Returns
        -------
        float
            Cell area in the model coordinate units squared.
        """
        # Get the area of the cell with the given index
        area = self.get_sfincs_cell_area(index)
        return area

    def get_xz_yz(self) -> None:
        """Retrieve pointers to the cell x/y coordinate arrays.

        Returns
        -------
        None
        """
        self.xz = self.get_value_ptr("z_xz")
        self.yz = self.get_value_ptr("z_yz")

    def get_zb(self) -> None:
        """Retrieve a pointer to the bed level array.

        Returns
        -------
        None
        """
        self.zb = self.get_value_ptr("zb")

    def get_subgrid_z_zmin(self) -> None:
        """Retrieve a pointer to the subgrid minimum cell-centre bed level array.

        Only valid for subgrid runs.  The pointer stays in sync with the
        kernel's ``subgrid_z_zmin``, which is mutated in place by
        ``update_bed_level`` when an external delta is applied via
        ``dzbext``.

        Returns
        -------
        None
        """
        self.subgrid_z_zmin = self.get_value_ptr("subgrid_z_zmin")

    def get_zs(self) -> None:
        """Retrieve a pointer to the water level array at the current time step.

        Returns
        -------
        None
        """
        self.zs = self.get_value_ptr("zs")

    def get_qext(self) -> None:
        """Retrieve a pointer to the external flux array.

        Returns
        -------
        None
        """
        self.qext = self.get_value_ptr("qext")

    def get_uorb(self) -> None:
        """Retrieve a pointer to the orbital velocity array.

        Returns
        -------
        None
        """
        self.uorb = self.get_value_ptr("uorb")

    def _set_logical(self, flag_name: str, value: bool) -> None:
        """Toggle a boolean flag in the SFINCS kernel via the BMI.

        Parameters
        ----------
        flag_name : str
            Kernel-side flag name (e.g. ``"qext"`` or ``"dzbext"``).
        value : bool
            ``True`` to enable the flag, ``False`` to disable it.
        """
        ival = (c_int * 1)(1 if value else 0)
        self._execute_function(
            self.lib.set_logical, c_char_p(flag_name.encode("utf-8")), ival
        )

    def get_dzbext(self) -> None:
        """Enable and retrieve a pointer to the external delta-bed-level array.

        Toggles ``use_dzbext`` on in the kernel (which lazily allocates the
        array on first enable) and stores a NumPy view of it in
        ``self.dzbext``.

        Bed level updates need a SFINCS shared library that has ``dzbext``
        and ``update_bed_level`` in its BMI (Deltares/SFINCS pull request
        #475, "bed level change during a run through BMI").

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            If the SFINCS shared library does not support bed level updates.
        """
        if not hasattr(self.lib, "update_bed_level"):
            raise RuntimeError(
                "This SFINCS library does not support bed level updates "
                "through BMI (no 'update_bed_level'). Use a SFINCS build "
                "that includes them (Deltares/SFINCS pull request #475)."
            )
        self._set_logical("dzbext", True)
        self.dzbext = self.get_value_ptr("dzbext")

    def set_bed_level(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        z: np.ndarray | None = None,
        zb0: np.ndarray | None = None,
    ) -> None:
        """Set the bed level by interpolating regular-grid data to the SFINCS grid.

        The new absolute bed is interpolated from the supplied regular grid
        (see :func:`interp2`), the delta against the live kernel-side
        baseline is written into ``self.dzbext``, and the kernel applies it
        via ``update_bed_level``.  Cells outside the supplied grid keep
        their current bed level (or get *zb0* if that is given).

        For non-subgrid models the baseline is ``self.zb``; for subgrid
        models it is ``self.subgrid_z_zmin``.  Both are live pointers into
        the kernel and are mutated in place by ``update_bed_level``, so no
        Python-side cache of the previous bed is needed.

        Parameters
        ----------
        x : numpy.ndarray, optional
            1-D, strictly monotonic x-coordinates of the source grid.
        y : numpy.ndarray, optional
            1-D, strictly monotonic y-coordinates of the source grid.
        z : numpy.ndarray, optional
            New bed level values (m) on the source grid, shape
            ``(len(y), len(x))``.
        zb0 : numpy.ndarray, optional
            If provided, *z* is added to *zb0* rather than used directly.

        Returns
        -------
        None

        Notes
        -----
        The kernel lifts the water surface over the moving wet cells in
        ``update_bed_level``; do not change ``zs`` for the bed level change
        yourself.
        """

        if x is None or y is None or z is None:
            return

        if not hasattr(self, "dzbext"):
            self.get_dzbext()

        # Baseline absolute bed: live kernel pointer, mutated in place by
        # update_bed_level.  Subgrid mode: subgrid_z_zmin (cell-centre min);
        # non-subgrid: zb.
        if getattr(self, "subgrid", False):
            zb_prev = np.asarray(self.subgrid_z_zmin[:])
        else:
            zb_prev = np.asarray(self.zb[:])

        # New bed level (or change w.r.t. zb0); NaN outside the source grid
        zb = interp2(x, y, z, self.xz, self.yz)
        outside = np.isnan(zb)

        if zb0 is not None:
            # No change w.r.t. zb0 outside the source grid
            zb[outside] = 0.0
            zb = zb0[:].copy() + zb
        else:
            # Keep the current bed level outside the source grid
            zb[outside] = zb_prev[outside]

        # Delta to push to the kernel
        dzb = (zb - zb_prev).astype(np.float32, copy=False)

        # Stash the delta in the kernel-side dzbext array, then apply
        self.dzbext[:] = dzb
        try:
            self.update_bed_level()
        finally:
            # Reset dzbext (also if the update fails), so that no pending
            # delta is left in the kernel
            self.dzbext[:] = 0.0

    def set_bed_level_change(
        self,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        dz: np.ndarray | None = None,
    ) -> None:
        """Apply an incremental bed level change to the current bed level.

        Useful for simulating dynamic faulting or landslides.  The change is
        added to the bed level as it is now (not to the initial bed), so
        pass the change since the previous call, not a cumulative change.
        The supplied change is given on a regular grid (see :func:`interp2`),
        interpolated to the SFINCS grid and pushed to the kernel via
        ``self.dzbext`` and ``update_bed_level``; this routine no longer
        touches ``self.zb``, ``self.subgrid_z_zmin``, or
        ``self.subgrid_z_zmax`` directly.

        Parameters
        ----------
        x : numpy.ndarray, optional
            1-D, strictly monotonic x-coordinates of the source grid.
        y : numpy.ndarray, optional
            1-D, strictly monotonic y-coordinates of the source grid.
        dz : numpy.ndarray, optional
            Bed level change (m) on the source grid, shape
            ``(len(y), len(x))``, relative to the current bed level (i.e.
            an incremental delta).  Cells outside the source grid do not
            change.

        Returns
        -------
        None

        Notes
        -----
        The kernel lifts the water surface over the moving wet cells in
        ``update_bed_level``; do not change ``zs`` for the bed level change
        yourself.
        """

        if x is None or y is None or dz is None:
            return

        if not hasattr(self, "dzbext"):
            self.get_dzbext()

        # Interpolate the delta to the SFINCS grid
        dzb = interp2(x, y, dz, self.xz, self.yz)
        dzb[np.isnan(dzb)] = 0.0
        dzb = dzb.astype(np.float32, copy=False)

        # Push to kernel and apply
        self.dzbext[:] = dzb
        try:
            self.update_bed_level()
        finally:
            # Reset dzbext (also if the update fails), so that no pending
            # delta is left in the kernel
            self.dzbext[:] = 0.0

    def update_bed_level(self) -> None:
        """Apply ``self.dzbext`` to the SFINCS kernel's bed-level arrays.

        For non-subgrid models this updates ``zb``; for subgrid models it
        updates ``subgrid_z_zmin``/``subgrid_z_zmax`` (cell centres) and
        ``subgrid_uv_zmin``/``subgrid_uv_zmax`` (uv points), with the uv zmin
        clamped from below by the cell-centre zmin of the two neighbours.
        ``zbuvmx`` is also recomputed for non-subgrid runs.

        Returns
        -------
        None
        """
        self._execute_function(self.lib.update_bed_level)

    def update_apparent_roughness(self, uorb: np.ndarray) -> None:
        """Update the apparent roughness using the orbital velocity.

        Parameters
        ----------
        uorb : numpy.ndarray
            Orbital velocity array (m/s) at each cell.

        Returns
        -------
        None
        """
        if not hasattr(self, "uorb"):
            self.get_uorb()
        self.uorb[:] = uorb
        self._execute_function(self.lib.update_apparent_roughness)

    def get_sfincs_cell_index(self, x, y):
        indx = c_int(0)
        self._execute_function(
            self.lib.get_sfincs_cell_index,
            byref(c_double(x)),
            byref(c_double(y)),
            byref(indx),
        )
        # Index is 1-based in sfincs, so we need to subtract 1 to get the 0-based index
        return indx.value - 1

    def get_cell_indices(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Find the cell indices for a set of (x, y) query points.

        Parameters
        ----------
        x : numpy.ndarray
            X-coordinates of the query points.
        y : numpy.ndarray
            Y-coordinates of the query points (same size as *x*).

        Returns
        -------
        numpy.ndarray
            Zero-based cell index array (int32), 1-D with one index per
            point (multi-dimensional input is flattened).
        """
        # Convert x and y to contiguous 1-D double arrays: the kernel reads
        # n adjacent doubles from each pointer
        x = np.ascontiguousarray(x, dtype=np.float64).ravel()
        y = np.ascontiguousarray(y, dtype=np.float64).ravel()
        if x.size != y.size:
            raise ValueError("x and y must have the same number of points.")
        n = x.size
        indx = np.empty(n, dtype=np.int32)
        # Convert to pointers
        x_ptr = x.ctypes.data_as(POINTER(c_double))
        y_ptr = y.ctypes.data_as(POINTER(c_double))
        indx_ptr = indx.ctypes.data_as(POINTER(c_int))

        self._execute_function(
            self.lib.get_sfincs_cell_indices, x_ptr, y_ptr, indx_ptr, c_int(n)
        )

        # Index is 1-based in sfincs, so we need to subtract 1 to get the 0-based index
        return indx - 1

    def get_sfincs_cell_area(self, index):
        area = c_double(0.0)
        self._execute_function(
            self.lib.get_sfincs_cell_area, byref(c_int(index + 1)), byref(area)
        )
        return area.value

    def update_water_level(self, t: float) -> None:
        """No-op placeholder for water level update hook.

        Parameters
        ----------
        t : float
            Current simulation time (s).

        Returns
        -------
        None
        """

    def run_timestep(self) -> float:
        """Advance the model by one time step and return the new simulation time.

        Returns
        -------
        float
            Updated simulation time (s).
        """
        self.update()
        return self.get_current_time()


def interp2(
    x0: np.ndarray,
    y0: np.ndarray,
    z0: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    method: str = "linear",
) -> np.ndarray:
    """Interpolate a 2-D field from a regular grid to scattered points.

    Parameters
    ----------
    x0 : numpy.ndarray
        1-D array of x-coordinates of the source grid.
    y0 : numpy.ndarray
        1-D array of y-coordinates of the source grid.
    z0 : numpy.ndarray
        2-D array of values on the source grid, shape ``(len(y0), len(x0))``.
    x1 : numpy.ndarray
        X-coordinates of the target points (1-D or 2-D).
    y1 : numpy.ndarray
        Y-coordinates of the target points (same shape as *x1*).
    method : str, optional
        Interpolation method passed to
        :class:`~scipy.interpolate.RegularGridInterpolator`.
        Defaults to ``"linear"``.

    Returns
    -------
    numpy.ndarray
        Interpolated values at the target points; same shape as *x1*.
        Points outside the source grid are filled with ``NaN``.
    """

    # meanx = np.mean(x0)
    # meany = np.mean(y0)
    # x0 -= meanx
    # y0 -= meany
    # x1 -= meanx
    # y1 -= meany

    f = RegularGridInterpolator(
        (y0, x0), z0, bounds_error=False, fill_value=np.nan, method=method
    )
    # reshape x1 and y1
    if x1.ndim > 1:
        sz = x1.shape
        x1 = x1.reshape(sz[0] * sz[1])
        y1 = y1.reshape(sz[0] * sz[1])
        # interpolate
        z1 = f((y1, x1)).reshape(sz)
    else:
        z1 = f((y1, x1))

    return z1
