"""Tests for the topobathy and index COG workflows."""

from os.path import join

import numpy as np
import pytest
import rasterio
from affine import Affine

from hydromt_sfincs import SfincsModel
from hydromt_sfincs.workflows.cog import create_index_cog, create_topobathy_cog
from hydromt_sfincs.workflows.downscaling import make_index_cog

RES = 200.0
ELEVATION_LIST = [{"elevation": "merit_hydro"}]


@pytest.mark.parametrize("dem_rotation", [0, 30])
def test_index_cog_uses_full_dem_transform(tmp_path, dem_rotation):
    model = SfincsModel(root=tmp_path / "model", mode="w", write_gis=False)
    model.grid.create(
        x0=500000,
        y0=5000000,
        dx=150,
        dy=150,
        nmax=3,
        mmax=5,
        rotation=30,
        epsg=32631,
    )
    transform = (
        Affine.translation(500000, 5000000)
        * Affine.rotation(dem_rotation)
        * Affine.translation(-50, -50)
        * Affine.scale(25)
    )
    width, height = 34, 22
    dem = tmp_path / "dem.tif"
    with rasterio.open(
        dem,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="float32",
        crs=model.crs,
        transform=transform,
    ) as dst:
        dst.write(np.zeros((height, width), dtype="float32"), 1)

    output = tmp_path / "index.tif"
    create_index_cog(model, output, dem, nrmax=8)
    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    x, y = transform * (cols + 0.5, rows + 0.5)
    expected = np.asarray(model.grid.get_indices_at_points(x, y))
    with rasterio.open(output) as src:
        expected[expected == -999] = src.nodata
        np.testing.assert_array_equal(src.read(1), expected)
        assert src.transform == transform


@pytest.mark.parametrize("model_fixture", ["model", "quadtree_model"])
def test_topobathy_and_index_cog(model_fixture, request, tmp_path):
    mod = request.getfixturevalue(model_fixture)
    fn_topo = join(tmp_path, "topobathy.tif")
    fn_index = join(tmp_path, "index.tif")

    create_topobathy_cog(mod, ELEVATION_LIST, fn_topo, res=RES)

    xmin, ymin, xmax, ymax = mod.bounds
    with rasterio.open(fn_topo) as src:
        # north-up raster covering the model bounds, rounded out to RES
        assert src.transform.e < 0
        assert src.bounds.left <= xmin < src.bounds.left + RES
        assert src.bounds.right - RES < xmax <= src.bounds.right
        assert src.bounds.bottom <= ymin < src.bounds.bottom + RES
        assert src.bounds.top - RES < ymax <= src.bounds.top
        assert src.width == round((src.bounds.right - src.bounds.left) / RES)
        assert src.height == round((src.bounds.top - src.bounds.bottom) / RES)
        assert np.isnan(src.nodata)
        assert np.all(np.isfinite(src.read(1)))
        shape, transform = src.shape, src.transform

    create_index_cog(mod, fn_index, fn_topo)

    with rasterio.open(fn_index) as src:
        assert src.shape == shape
        assert src.transform == transform
        assert src.dtypes[0] == "uint32"
        assert src.nodata == 2147483647
        index = src.read(1)
        # some pixels fall inside and some outside the active grid
        assert np.any(index != src.nodata)
        assert np.any(index == src.nodata)


def test_topobathy_cog_river_list_none(model, tmp_path):
    fn = join(tmp_path, "topobathy.tif")
    model.grid_component.create_topobathy_cog(
        fn, ELEVATION_LIST, resolution=RES, river_list=None
    )
    with rasterio.open(fn) as src:
        assert src.width > 0 and src.height > 0


def test_make_index_cog_deprecated_keywords(model, tmp_path):
    fn_topo = join(tmp_path, "topobathy.tif")
    fn_index = join(tmp_path, "index.tif")
    create_topobathy_cog(model, ELEVATION_LIST, fn_topo, res=RES)

    # the deprecated alias must keep accepting the old keyword names
    with pytest.warns(FutureWarning):
        make_index_cog(model=model, indices_fn=fn_index, topobathy_fn=fn_topo)

    with rasterio.open(fn_index) as src, rasterio.open(fn_topo) as ref:
        assert src.shape == ref.shape
