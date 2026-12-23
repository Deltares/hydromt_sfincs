"""Tests for hydromt_sfincs.workflows.flood_map (FloodMap and structure-aware index)."""

import numpy as np
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin
from shapely.geometry import LineString

from hydromt_sfincs.components.quadtree.subgrid_quadtree_builder import (
    process_block_cell_planes,
    process_block_cells,
)
from hydromt_sfincs.workflows.flood_map import (
    FloodMap,
    apply_structures_to_index_cog,
    read_structures_from_index,
)

# Small regular case: NMAX x MMAX cells of DX m, REFI x REFI pixels per cell
NMAX, MMAX, DX, REFI, NLEV = 4, 6, 20.0, 10, 8
PX = DX / REFI
X0, Y0 = 500000.0, 1900000.0
CRS = "EPSG:32620"
INDEX_NODATA = 2147483647


def _pixel_xy():
    """Pixel centre coordinates, [n pixel, m pixel] with n running with y."""
    x = X0 + (np.arange(MMAX * REFI) + 0.5) * PX
    y = Y0 + (np.arange(NMAX * REFI) + 0.5) * PX
    return np.meshgrid(x, y)


def _write_case(tmp_path, zg):
    """Write the topobathy and index rasters and the subgrid file for elevations
    ``zg`` ([n pixel, m pixel]). Cell id = n * MMAX + m. Returns the file names and
    the cell geometry."""
    transform = from_origin(X0, Y0 + NMAX * DX, PX, PX)
    profile = dict(
        driver="GTiff",
        height=NMAX * REFI,
        width=MMAX * REFI,
        count=1,
        crs=CRS,
        transform=transform,
    )
    dem = tmp_path / "dem.tif"
    with rasterio.open(dem, "w", dtype="float32", nodata=-9999.0, **profile) as dst:
        dst.write(np.flipud(zg).astype("float32"), 1)  # raster rows run north to south

    nn, mm = np.meshgrid(np.arange(NMAX), np.arange(MMAX), indexing="ij")
    cell = (nn * MMAX + mm).astype("uint32")
    index = tmp_path / "index.tif"
    with rasterio.open(
        index, "w", dtype="uint32", nodata=INDEX_NODATA, **profile
    ) as dst:
        dst.write(np.flipud(np.kron(cell, np.ones((REFI, REFI), "uint32"))), 1)

    n, m = nn.ravel(), mm.ravel()
    yc = Y0 + (n + 0.5) * DX
    xc = X0 + (m + 0.5) * DX
    args = (zg, n.size, n, m, yc, 0, 0, PX, PX, REFI, NLEV, 999.0, False)
    z_zmin, z_zmax, z_volmax, z_level = process_block_cells(*args)
    z_zmean, z_dzbdx, z_dzbdy, z_volmax_res, z_level_res = process_block_cell_planes(
        *args, 0.0
    )
    ds = xr.Dataset(
        {
            "z_zmin": ("np", z_zmin),
            "z_zmax": ("np", z_zmax),
            "z_volmax": ("np", z_volmax),
            "z_level": (("np", "levels"), z_level.T),
            "z_zmean": ("np", z_zmean),
            "z_dzbdx": ("np", z_dzbdx),
            "z_dzbdy": ("np", z_dzbdy),
            "z_volmax_res": ("np", z_volmax_res),
            "z_level_res": (("np", "levels"), z_level_res.T),
        }
    )
    subgrid = tmp_path / "sfincs_subgrid.nc"
    ds.to_netcdf(subgrid)
    geom = dict(xc=xc, yc=yc, area=np.full(n.size, DX * DX), n=n + 1, m=m + 1)
    return dem, index, subgrid, geom


@pytest.fixture
def tilted(tmp_path):
    """Plane rising 5 % to the east and 2 % to the north, 10 m above datum."""
    xx, yy = _pixel_xy()
    zg = 10.0 + 0.05 * (xx - X0) + 0.02 * (yy - Y0)
    return _write_case(tmp_path, zg) + (zg,)


def _depth(fm):
    """Flood depth as [n pixel, m pixel] (south to north), like ``zg``."""
    return np.flipud(fm.ds[fm.data_array_name].to_numpy())


def _cell_volumes(h):
    """Volume per cell (m3) of a depth array [n pixel, m pixel]."""
    hc = np.nan_to_num(h).reshape(NMAX, REFI, MMAX, REFI)
    return hc.sum(axis=(1, 3)).ravel() * PX * PX


def test_level_method(tilted):
    dem, index, _, geom, zg = tilted
    zs = 11.013 + 0.5 * np.arange(NMAX * MMAX)
    fm = FloodMap(topobathy_file=dem, index_file=index, hmin=0.05)
    fm.set_water_level(zs)
    fm.make()
    h = _depth(fm)
    expected = np.kron(zs.reshape(NMAX, MMAX), np.ones((REFI, REFI))) - zg
    expected[expected < 0.05] = np.nan
    np.testing.assert_allclose(h, expected, atol=1e-4, equal_nan=True)
    fm.close()


def test_cell_layout_maps_2d_output(tilted):
    """2-D (n, m) map output gives the same map as cell-ordered values."""
    dem, index, _, geom, _ = tilted
    zs = 11.0 + 0.5 * np.arange(NMAX * MMAX)
    fm = FloodMap(topobathy_file=dem, index_file=index, hmin=0.05)
    fm.set_water_level(zs)
    fm.make()
    h1 = _depth(fm)

    with pytest.raises(ValueError, match="set_cell_layout"):
        fm.set_water_level(zs.reshape(NMAX, MMAX))
    fm.set_cell_layout(geom["n"], geom["m"])
    fm.set_water_level(zs.reshape(NMAX, MMAX))
    fm.make()
    np.testing.assert_array_equal(_depth(fm), h1)
    fm.close()


@pytest.mark.parametrize("surface_mode", ["cell", "blend", "trend"])
def test_slope_method_gives_uniform_sheet_on_plane(tilted, surface_mode):
    """A thin sheet on a plane: the slope method draws the same depth everywhere,
    where a horizontal surface would put the water in the low corner of each cell."""
    dem, index, subgrid, geom, _ = tilted
    depth = 0.1
    volume = np.full(NMAX * MMAX, depth * DX * DX)
    fm = FloodMap(topobathy_file=dem, index_file=index, hmin=0.0)
    fm.set_subgrid(subgrid, geom["xc"], geom["yc"], geom["area"])
    fm.set_slope_options(surface_mode=surface_mode, flat_level_rule=False)
    fm.set_volume(volume)
    fm.make()
    h = _depth(fm)
    assert np.isfinite(h).all()
    np.testing.assert_allclose(h, depth, atol=2e-3)
    np.testing.assert_allclose(_cell_volumes(h), volume, rtol=0.02)
    fm.close()


def test_defaults_are_blend_and_flat_level_rule(tilted):
    dem, index, *_ = tilted
    fm = FloodMap(topobathy_file=dem, index_file=index)
    assert fm.method == "level"
    assert fm.surface_mode == "blend"
    assert fm.flat_level_rule is True
    fm.close()


def test_horizontal_cells_hold_their_volume(tilted):
    """Cells that keep a horizontal surface (here all of them, through slope_zmin)
    are drawn at the level that holds the cell volume on the topobathy pixels, not
    at the water level of the solver."""
    dem, index, subgrid, geom, _ = tilted
    rng = np.random.default_rng(0)
    volume = rng.uniform(5.0, 150.0, NMAX * MMAX)
    fm = FloodMap(topobathy_file=dem, index_file=index, hmin=0.0)
    fm.set_subgrid(subgrid, geom["xc"], geom["yc"], geom["area"])
    fm.set_slope_options(slope_zmin=1.0e6, surface_mode="cell", flat_level_rule=False)
    fm.set_water_level(np.full(NMAX * MMAX, 9.0))  # below the bed: would be dry
    fm.set_volume(volume)
    fm.make()
    h = _depth(fm)
    np.testing.assert_allclose(_cell_volumes(h), volume, rtol=1e-3)
    # horizontal surface per cell: the water sits in the low part of each cell
    wet = np.isfinite(h) & (h > 0.0)
    assert 0.05 < wet.mean() < 0.95
    fm.close()


def test_dry_cells_stay_dry(tilted):
    dem, index, subgrid, geom, _ = tilted
    volume = np.full(NMAX * MMAX, 0.1 * DX * DX)
    volume[[0, 7, 23]] = np.nan  # dry cells, as in SFINCS output
    fm = FloodMap(topobathy_file=dem, index_file=index, hmin=0.01)
    fm.set_subgrid(subgrid, geom["xc"], geom["yc"], geom["area"])
    fm.set_slope_options(surface_mode="cell", flat_level_rule=False)
    fm.set_volume(volume)
    fm.make()
    vols = _cell_volumes(_depth(fm))
    np.testing.assert_array_equal(vols[[0, 7, 23]], 0.0)
    assert (np.delete(vols, [0, 7, 23]) > 0.0).all()
    fm.close()


def test_set_subgrid_needs_slope_tables(tilted, tmp_path):
    dem, index, subgrid, geom, _ = tilted
    with xr.open_dataset(subgrid) as ds:
        plain = ds.drop_vars(["z_dzbdx", "z_level_res"]).load()
    fm = FloodMap(topobathy_file=dem, index_file=index)
    with pytest.raises(ValueError, match="z_dzbdx"):
        fm.set_subgrid(plain, geom["xc"], geom["yc"], geom["area"])
    with pytest.raises(ValueError, match="'level' or 'slope'"):
        fm.set_method("other")
    fm.close()


def test_write(tilted, tmp_path):
    """NetCDF holds the depths. A GeoTIFF is a coloured RGBA image, unless the colour
    map is switched off, in which case it holds the depths too."""
    dem, index, *_ = tilted
    fm = FloodMap(topobathy_file=dem, index_file=index, hmin=0.05)
    fm.set_water_level(np.full(NMAX * MMAX, 12.013))
    fm.make()
    h = fm.ds[fm.data_array_name].to_numpy()

    fm.write(str(tmp_path / "depth.nc"))
    with xr.open_dataset(tmp_path / "depth.nc") as ds:
        np.testing.assert_allclose(ds["water_depth"].to_numpy(), h, equal_nan=True)

    fm.cmap = None
    fm.write(str(tmp_path / "depth.tif"))
    with rasterio.open(tmp_path / "depth.tif") as src:
        assert src.crs.to_epsg() == 32620
        assert src.count == 1
        np.testing.assert_allclose(src.read(1), h, atol=1e-5, equal_nan=True)

    pytest.importorskip("matplotlib")
    fm.cmap = "jet"
    fm.write(str(tmp_path / "rgba.tif"))
    with rasterio.open(tmp_path / "rgba.tif") as src:
        assert src.count == 4
        alpha = src.read(4)
    np.testing.assert_array_equal(alpha > 0, np.isfinite(h))
    fm.close()


def test_structure_aware_index(tilted, tmp_path):
    """A wall running north-south through a column of cells: pixels on the far side
    of the wall from their own cell centre are handed to a cell on their own side,
    and the blocked neighbours are stored in bands 2-4."""
    dem, index, _, geom, _ = tilted
    xw = X0 + 2.0 * DX + 0.3 * DX  # through the cells with m = 2, west of the centre
    wall = LineString([(xw, Y0 - 5.0), (xw, Y0 + NMAX * DX + 5.0)])
    out = tmp_path / "index_wall.tif"
    nchanged = apply_structures_to_index_cog(index, out, [wall], geom["xc"], geom["yc"])
    assert nchanged > 0

    with rasterio.open(index) as s0, rasterio.open(out) as s1:
        i0 = s0.read(1)
        assert s1.count == 4
        i1 = s1.read(1)
        blocked = s1.read([2, 3, 4])
        nodata = s1.nodata
        x = s1.transform.c + (np.arange(s1.width) + 0.5) * s1.transform.a
    changed = i0 != i1
    assert int(changed.sum()) == nchanged
    # every pixel now belongs to a cell whose centre is on its own side of the wall
    xpix = np.broadcast_to(x, i1.shape)
    same_side = (xpix < xw) == (geom["xc"][i1.astype(int)] < xw)
    assert same_side.all()
    # only pixels between the wall and the old cell centre moved
    assert (xpix[changed] > X0 + 2.0 * DX).all() and (xpix[changed] < xw).all()
    assert (blocked != nodata).any()
    lines = read_structures_from_index(out)
    assert len(lines) == 1
    assert lines[0].equals_exact(wall, 1e-6)

    # the flood map picks up the corrected index: water west of the wall only
    zs = np.where(geom["xc"] < xw, 20.0, 5.0)  # east side below the bed
    for index_file, wet_east_of_wall in ((index, False), (out, False)):
        fm = FloodMap(topobathy_file=dem, index_file=index_file, hmin=0.05)
        fm.set_water_level(zs)
        fm.make()
        h = fm.ds[fm.data_array_name].to_numpy()
        fm.close()
        assert np.isfinite(h[:, x > xw + PX]).any() == wet_east_of_wall
    # with the plain index the strip between the wall and the cell centres is dry,
    # with the corrected index it is wet (it lies west of the wall)
    strip = (x > X0 + 2.0 * DX) & (x < xw)
    fm = FloodMap(topobathy_file=dem, index_file=index, hmin=0.05)
    fm.set_water_level(zs)
    fm.make()
    assert not np.isfinite(fm.ds[fm.data_array_name].to_numpy()[:, strip]).any()
    fm.close()
    fm = FloodMap(topobathy_file=dem, index_file=out, hmin=0.05)
    fm.set_water_level(zs)
    fm.make()
    assert np.isfinite(fm.ds[fm.data_array_name].to_numpy()[:, strip]).all()
    fm.close()


def _add_overviews(*files):
    for f in files:
        with rasterio.open(f, "r+") as dst:
            dst.build_overviews([2, 4], rasterio.enums.Resampling.nearest)


def test_overview_level(tilted):
    """rasterio counts overviews from 0, so the native resolution is None."""
    from hydromt_sfincs.workflows.flood_map import get_appropriate_overview_level

    dem, index, *_ = tilted
    with rasterio.open(dem) as src:
        assert get_appropriate_overview_level(src, 100.0) is None  # no overviews
    _add_overviews(dem, index)
    with rasterio.open(dem) as src:  # 2 m pixels, overviews of 4 and 8 m
        assert get_appropriate_overview_level(src, 3.0) is None
        assert get_appropriate_overview_level(src, 4.0) == 0
        assert get_appropriate_overview_level(src, 7.9) == 0
        assert get_appropriate_overview_level(src, 8.0) == 1
        assert get_appropriate_overview_level(src, 100.0) == 1


def test_make_returns_dataset_and_uses_max_pixel_size(tilted):
    dem, index, *_ = tilted
    _add_overviews(dem, index)
    zs = np.full(NMAX * MMAX, 30.0)

    fm = FloodMap(topobathy_file=dem, index_file=index, hmin=0.05)
    fm.set_water_level(zs)
    ds = fm.make()
    assert ds is fm.ds
    assert ds["water_depth"].shape == (NMAX * REFI, MMAX * REFI)
    # explicit argument: first overview (4 m)
    assert fm.make(max_pixel_size=5.0)["water_depth"].shape == (
        NMAX * REFI // 2,
        MMAX * REFI // 2,
    )
    fm.close()

    # the value given to the constructor is used when make() gets none ...
    fm = FloodMap(topobathy_file=dem, index_file=index, hmin=0.05, max_pixel_size=8.0)
    fm.set_water_level(zs)
    assert fm.make()["water_depth"].shape == (NMAX * REFI // 4, MMAX * REFI // 4)
    # ... and 0.0 still asks for the native resolution
    assert fm.make(max_pixel_size=0.0)["water_depth"].shape == (
        NMAX * REFI,
        MMAX * REFI,
    )
    fm.close()


def test_read_uses_data_array_name(tilted, tmp_path):
    dem, index, *_ = tilted
    fm = FloodMap(topobathy_file=dem, index_file=index, hmin=0.05)
    fm.set_water_level(np.full(NMAX * MMAX, 12.013))
    fm.make()
    fm.cmap = None
    fm.write(str(tmp_path / "depth.tif"))
    h = fm.ds["water_depth"].to_numpy()
    fm.close()

    fm2 = FloodMap(data_array_name="hmax")
    fm2.read(tmp_path / "depth.tif")
    assert list(fm2.ds.data_vars) == ["hmax"]
    np.testing.assert_allclose(fm2.ds["hmax"].to_numpy(), h, atol=1e-5, equal_nan=True)


def test_scalar_water_level(tilted):
    """One water level for all cells works in both methods; in the slope method the
    cell volumes are then recovered from the level."""
    dem, index, subgrid, geom, zg = tilted
    level = float(np.percentile(zg, 40))
    fm = FloodMap(topobathy_file=dem, index_file=index, hmin=0.0)
    for value in (level, np.float64(level), np.array(level)):
        fm.set_water_level(value)
        fm.set_method("level")
        fm.make()
        h = _depth(fm)
        np.testing.assert_allclose(
            np.nan_to_num(h), np.maximum(level - zg, 0.0), atol=1e-4
        )
    fm.set_subgrid(subgrid, geom["xc"], geom["yc"], geom["area"])
    fm.set_slope_options(surface_mode="cell", flat_level_rule=False)
    fm.set_water_level(level)
    fm.make()
    assert np.isfinite(_depth(fm)).any()
    fm.close()


def test_level_from_volume_table_inverts_the_table(tilted):
    """Without a water level, the level of a cell comes from its volume through the
    z_level table, for partly filled cells as well as full ones."""
    dem, index, subgrid, geom, _ = tilted
    fm = FloodMap(topobathy_file=dem, index_file=index)
    fm.set_subgrid(subgrid, geom["xc"], geom["yc"], geom["area"])
    sg = fm.subgrid
    rng = np.random.default_rng(1)
    for frac in (0.05, 0.4, 0.999, 1.5):
        vol = sg["z_volmax"] * frac * rng.uniform(0.9, 1.0, sg["z_volmax"].size)
        zs = fm._level_from_volume_table(vol)
        np.testing.assert_allclose(fm._cell_volume_from_level(zs), vol, rtol=1e-6)
        if frac < 1.0:  # partly filled: between the lowest pixel and z_zmax
            assert (zs > sg["z_level"][:, 0]).all() and (zs < sg["z_zmax"]).all()
    assert np.isneginf(fm._level_from_volume_table(np.zeros(NMAX * MMAX))).all()
    fm.close()


def test_map_overlay_without_extent(tilted, tmp_path):
    pytest.importorskip("matplotlib")
    dem, index, *_ = tilted
    fm = FloodMap(topobathy_file=dem, index_file=index, hmin=0.05)
    fm.set_water_level(np.full(NMAX * MMAX, 30.0))
    out = tmp_path / "overlay.png"
    assert fm.map_overlay(str(out), width=200) is True
    assert out.exists() and out.stat().st_size > 0
    fm.close()


# ---------------------------------------------------------------------------
# Structure-aware index COG made in one step by create_index_cog
# ---------------------------------------------------------------------------


def _topobathy_for(model, tmp_path, crs=None, res=None):
    """Flat topobathy raster covering the model region, optionally in another CRS."""
    region = model.region if crs is None else model.region.to_crs(crs)
    minx, miny, maxx, maxy = region.total_bounds
    res = res or (maxx - minx) / 200.0
    width = int(np.ceil((maxx - minx) / res))
    height = int(np.ceil((maxy - miny) / res))
    fn = tmp_path / "topobathy.tif"
    with rasterio.open(
        fn,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=region.crs,
        transform=from_origin(minx, maxy, res, res),
    ) as dst:
        dst.write(np.ones((height, width), "float32"), 1)
    return fn


def _wall_through(model):
    """A line through the middle of the model region, in the model CRS."""
    minx, miny, maxx, maxy = model.region.total_bounds
    xm = 0.5 * (minx + maxx) + 0.013 * (maxx - minx)
    return LineString(
        [(xm, miny + 0.2 * (maxy - miny)), (xm, maxy - 0.2 * (maxy - miny))]
    )


@pytest.mark.parametrize("fixture", ["model", "quadtree_model"])
def test_create_index_cog_with_structures(fixture, request, tmp_path):
    """structures=None gives the plain index; with a line the index has four bands
    and pixels near the line are handed to a cell on their own side. Both for the
    regular and the quadtree grid."""
    model = request.getfixturevalue(fixture)
    grid = model.grid_component
    dem = _topobathy_for(model, tmp_path)
    wall = _wall_through(model)

    plain = tmp_path / "index.tif"
    assert grid.create_index_cog(plain, dem) == 0
    aware = tmp_path / "index_wall.tif"
    nchanged = grid.create_index_cog(aware, dem, structures=[wall])
    assert nchanged > 0

    with rasterio.open(plain) as s0, rasterio.open(aware) as s1:
        assert s0.count == 1 and s1.count == 4
        i0, i1 = s0.read(1), s1.read(1)
        blocked = s1.read([2, 3, 4])
        nodata = s1.nodata
    assert int((i0 != i1).sum()) == nchanged
    # only active pixels change, and they stay active
    assert (i0[i0 != i1] != nodata).all() and (i1[i0 != i1] != nodata).all()
    assert (blocked != nodata).any()
    lines = read_structures_from_index(aware)
    assert len(lines) == 1 and lines[0].equals_exact(wall, 1e-6)

    # the same index as the separate function gives
    from hydromt_sfincs.workflows.cog import _cell_centres

    xc, yc = _cell_centres(model)
    two_step = tmp_path / "index_two_step.tif"
    assert apply_structures_to_index_cog(plain, two_step, [wall], xc, yc) == nchanged
    with rasterio.open(two_step) as s2:
        np.testing.assert_array_equal(s2.read(), np.concatenate([i1[None], blocked]))


def test_create_index_cog_structures_options(quadtree_model, tmp_path):
    grid = quadtree_model.grid_component
    dem = _topobathy_for(quadtree_model, tmp_path)
    out = tmp_path / "index.tif"

    with pytest.raises(ValueError, match="'model'"):
        grid.create_index_cog(out, dem, structures="everything")

    # "model": the thin dams and weirs of the model (this one has a weir)
    lines = []
    for component in (quadtree_model.thin_dams, quadtree_model.weirs):
        if len(component.data) > 0:  # an empty component has no geometry column
            lines += list(component.data.geometry)
    assert len(lines) > 0
    n_model = grid.create_index_cog(out, dem, structures="model")
    assert n_model > 0
    with rasterio.open(out) as src:
        assert src.count == 4
        from_model = src.read()
    explicit = tmp_path / "index_explicit.tif"
    assert grid.create_index_cog(explicit, dem, structures=lines) == n_model
    with rasterio.open(explicit) as src:
        np.testing.assert_array_equal(src.read(), from_model)

    # without any structure the plain index is written
    assert grid.create_index_cog(out, dem, structures=[]) == 0
    with rasterio.open(out) as src:
        assert src.count == 1
    assert not list(tmp_path.glob("*_structures_tmp*"))


def test_create_index_cog_with_structures_other_crs(quadtree_model, tmp_path):
    """The topobathy can be in another CRS than the model: the structures (given in
    the model CRS) are stored in the CRS of the raster."""
    dem = _topobathy_for(quadtree_model, tmp_path, crs=4326)
    wall = _wall_through(quadtree_model)
    out = tmp_path / "index.tif"
    nchanged = quadtree_model.grid_component.create_index_cog(
        out, dem, structures=[wall]
    )
    assert nchanged > 0
    with rasterio.open(out) as src:
        assert src.crs.to_epsg() == 4326 and src.count == 4
    stored = read_structures_from_index(out)[0]
    lon, lat = stored.coords[0]
    assert -180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0
