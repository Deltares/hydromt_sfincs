"""Tests for the optional slope tables of the subgrid (``slope_tables``), regular and quadtree."""

import numpy as np
import pytest
import xarray as xr

from hydromt_sfincs.components.quadtree.subgrid_quadtree_builder import (
    process_block_cell_planes,
)
from hydromt_sfincs.workflows.subgrid import cell_plane

SLOPE_VARS = ["z_zmean", "z_dzbdx", "z_dzbdy", "z_volmax_res", "z_level_res"]
STANDARD_VARS = ["z_zmin", "z_zmax", "z_volmax", "z_level"]


def _plane(ny, nx, dx, dy, sm, sn, z0):
    """Pixel elevations of a plane with slope sm along m (columns) and sn along n."""
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    return z0 + sm * (jj - 0.5 * (nx - 1)) * dx + sn * (ii - 0.5 * (ny - 1)) * dy


def test_cell_plane_recovers_plane():
    zgc = _plane(8, 8, 5.0, 4.0, 0.01, -0.02, 3.0)
    zmean, dzbdm, dzbdn, zres = cell_plane(zgc, 5.0, 4.0)
    assert zmean == pytest.approx(3.0)
    assert dzbdm == pytest.approx(0.01)
    assert dzbdn == pytest.approx(-0.02)
    np.testing.assert_allclose(zres, 0.0, atol=1e-12)


def test_cell_plane_residual_has_zero_mean_and_no_trend():
    rng = np.random.default_rng(0)
    zgc = _plane(10, 10, 2.0, 2.0, 0.05, 0.03, -1.0) + rng.normal(0.0, 0.2, (10, 10))
    zmean, dzbdm, dzbdn, zres = cell_plane(zgc, 2.0, 2.0)
    assert zmean == pytest.approx(np.mean(zgc))
    assert np.mean(zres) == pytest.approx(0.0, abs=1e-12)
    # a plane fitted through the residual is flat
    _, rm, rn, _ = cell_plane(zres, 2.0, 2.0)
    assert rm == pytest.approx(0.0, abs=1e-12)
    assert rn == pytest.approx(0.0, abs=1e-12)


def test_cell_plane_flat_cell():
    zmean, dzbdm, dzbdn, zres = cell_plane(np.full((6, 6), 2.5), 1.0, 1.0)
    assert (zmean, dzbdm, dzbdn) == (2.5, 0.0, 0.0)
    np.testing.assert_array_equal(zres, 0.0)


@pytest.mark.parametrize("rotation", [0.0, 30.0, 90.0, -45.0])
def test_block_slopes_are_in_true_x_and_y(rotation):
    """The slope along the grid axes is rotated to true x (east) and y (north)."""
    refi, nlev = 6, 5
    sm, sn = 0.01, -0.004  # along the grid m and n axes
    zg = _plane(refi, refi, 10.0, 10.0, sm, sn, 1.0)
    out = process_block_cell_planes(
        zg,
        1,
        np.array([0]),
        np.array([0]),
        np.array([0.0]),
        0,
        0,
        10.0,
        10.0,
        refi,
        nlev,
        999.0,
        False,
        rotation,
    )
    z_zmean, z_dzbdx, z_dzbdy, z_volmax_res, z_level_res = out
    c, s = np.cos(np.deg2rad(rotation)), np.sin(np.deg2rad(rotation))
    assert z_zmean[0] == pytest.approx(1.0)
    assert z_dzbdx[0] == pytest.approx(sm * c - sn * s, rel=1e-5)
    assert z_dzbdy[0] == pytest.approx(sm * s + sn * c, rel=1e-5)
    # the slope magnitude does not depend on the rotation
    assert np.hypot(z_dzbdx[0], z_dzbdy[0]) == pytest.approx(np.hypot(sm, sn), rel=1e-5)
    # a planar cell has no residual relief (subgrid_v_table separates equal
    # elevations by 1e-6 m, as it does for the standard tables)
    np.testing.assert_allclose(z_level_res[:, 0], 0.0, atol=1e-5)
    assert z_level_res.shape == (nlev, 1)
    assert np.isfinite(z_volmax_res[0])


def _tilted_plane(model, sx, sy):
    """Elevation raster z = sx * x + sy * y (+ offset) covering the model, in its CRS."""
    xmin, ymin, xmax, ymax = model.region.to_crs(model.crs).total_bounds
    pad, res = 2000.0, 20.0
    x = np.arange(xmin - pad, xmax + pad, res)
    y = np.arange(ymax + pad, ymin - pad, -res)
    xx, yy = np.meshgrid(x, y)
    z = sx * (xx - xmin) + sy * (yy - ymin) + 5.0
    da = xr.DataArray(
        z.astype("float32"), coords={"y": y, "x": x}, dims=("y", "x"), name="elevation"
    )
    return da.rio.write_crs(model.crs)


def test_slope_tables_are_optional(quadtree_model):
    """Off (default): the subgrid file is unchanged. On: five extra cell variables, and
    on a tilted plane the slopes are those of the plane in true x/y (the grid of the
    test model is rotated)."""
    sx, sy = 0.002, -0.001
    da = _tilted_plane(quadtree_model, sx, sy)
    kwargs = dict(
        elevation_list=[{"elevation": da}],
        nr_subgrid_pixels=6,
        nr_levels=5,
        write_dep_tif=False,
        quiet=True,
    )

    quadtree_model.quadtree_subgrid.create(**kwargs)
    off = quadtree_model.quadtree_subgrid.data.copy(deep=True)
    for name in SLOPE_VARS:
        assert name not in off

    quadtree_model.quadtree_subgrid.create(slope_tables=True, **kwargs)
    on = quadtree_model.quadtree_subgrid.data
    for name in SLOPE_VARS:
        assert name in on
        assert np.all(np.isfinite(on[name].values))
    # the standard tables are the same with and without the slope tables
    for name in STANDARD_VARS + ["uv_zmin", "uv_havg", "uv_nrep"]:
        np.testing.assert_array_equal(on[name].values, off[name].values)

    assert abs(quadtree_model.quadtree_grid.data.attrs["rotation"]) > 1.0
    np.testing.assert_allclose(on["z_dzbdx"].values, sx, rtol=0.02)
    np.testing.assert_allclose(on["z_dzbdy"].values, sy, rtol=0.02)
    assert on["z_level_res"].dims == ("np", "levels")
    # a plane leaves (almost) no residual relief
    assert float(np.abs(on["z_level_res"]).max()) < 0.02


def test_slope_tables_regular_grid(model, tmp_path):
    """Regular grid. Off (default): no slope tables. On: five extra cell variables, and
    on a tilted plane the slopes are those of the plane in true x/y (the grid of the
    test model is rotated). The tables are written to and read from the netcdf file."""
    sx, sy = 0.002, -0.001
    da = _tilted_plane(model, sx, sy)
    kwargs = dict(elevation_list=[{"elevation": da}], nr_subgrid_pixels=6, nr_levels=5)

    model.subgrid.create(**kwargs)
    off = model.subgrid.data.copy(deep=True)
    for name in SLOPE_VARS:
        assert name not in off

    model.subgrid.create(slope_tables=True, **kwargs)
    on = model.subgrid.data.copy(deep=True)
    active = model.grid.mask.values > 0
    for name in SLOPE_VARS:
        assert name in on
        assert np.all(np.isfinite(on[name].values[..., active]))
    # the standard tables are the same with and without the slope tables
    for name in STANDARD_VARS + ["u_zmin", "u_havg", "v_nrep"]:
        np.testing.assert_array_equal(on[name].values, off[name].values)

    assert abs(model.grid.rotation) > 1.0
    # (tolerance: the plane is resampled from a 20 m raster to the rotated pixels)
    np.testing.assert_allclose(on["z_dzbdx"].values[active], sx, rtol=0.05)
    np.testing.assert_allclose(on["z_dzbdy"].values[active], sy, rtol=0.05)
    # a plane leaves (almost) no residual relief
    assert float(np.abs(on["z_level_res"].values[:, active]).max()) < 0.02

    # written for the active cells, and read back unchanged
    fn = str(tmp_path / "sfincs_subgrid.nc")
    model.subgrid.write_netcdf(fn)
    with xr.open_dataset(fn) as ds:
        for name in SLOPE_VARS:
            assert name in ds
        assert ds["z_dzbdx"].dims == ("np",)
        assert set(ds["z_level_res"].dims) == {"np", "levels"}
    model.subgrid.read_netcdf(fn)
    for name in SLOPE_VARS:
        np.testing.assert_array_equal(
            model.subgrid.data[name].values[..., active], on[name].values[..., active]
        )
