"""Tests for the SnapWave spatially varying bottom friction on quadtree grids."""

import numpy as np
import pytest
import xarray as xr

from hydromt_sfincs.sfincs import SfincsModel


def test_snapwave_quadtree_roughness_default_matches_uniform(quadtree_model_config):
    # without datasets the file reproduces SnapWave's uniform friction with ratios
    model = quadtree_model_config
    model.quadtree_grid.read()
    model.config.set("snapwave_fw", 0.2)
    model.config.set("snapwave_fw_ratio", 0.5)
    model.config.set("snapwave_fwig", 0.1)
    model.config.set("rgh_lev_land", 1.0)

    model.quadtree_snapwave_roughness.create()

    z = model.quadtree_grid.data["z"].values
    fw = model.quadtree_grid.data["snapwave_fw"].values
    fwig = model.quadtree_grid.data["snapwave_fwig"].values
    np.testing.assert_allclose(fw, np.where(z > 1.0, 0.1, 0.2), rtol=1e-6)
    np.testing.assert_allclose(fwig, 0.1, rtol=1e-6)  # snapwave_fwig_ratio = 1
    assert model.config.get("snapwave_fwfile") == "snapwave_fw.nc"


def test_snapwave_quadtree_roughness_from_dataset(model, quadtree_model):
    # friction from a gridded dataset, remaining cells from the constant values
    fw = xr.where(model.grid.data["dep"] < 0, 0.05, 0.3).astype(np.float32)
    fw.raster.set_nodata(np.nan)
    fw.raster.set_crs(model.crs)

    quadtree_model.quadtree_snapwave_roughness.create(
        fw_list=[{"fw": fw, "reproj_method": "nearest"}],
        fw_sea=0.01,
        fwig_sea=0.02,
        fwig_land=0.02,
    )

    data = quadtree_model.quadtree_snapwave_roughness.data
    assert set(data.data_vars) == {"snapwave_fw", "snapwave_fwig"}
    fw_qt = data["snapwave_fw"].values
    assert not np.isnan(fw_qt).any()
    # dataset values where it covers the grid, fw_sea (0.01) in cells outside it
    np.testing.assert_allclose(np.unique(fw_qt), [0.01, 0.05, 0.3], rtol=1e-6)
    np.testing.assert_allclose(data["snapwave_fwig"].values, 0.02, rtol=1e-6)


def test_snapwave_quadtree_roughness_lulc_requires_reclass_table(quadtree_model):
    with pytest.raises(IOError, match="reclass_table"):
        quadtree_model.quadtree_snapwave_roughness.create(
            fw_list=[{"lulc": "vito_2015"}]
        )


def test_snapwave_quadtree_roughness_write_read(quadtree_model):
    # layers go to snapwave_fwfile (as read by SFINCS), not to sfincs.nc
    quadtree_model.quadtree_snapwave_roughness.create(fw_sea=0.1, fw_land=0.2)
    quadtree_model.quadtree_grid.write()
    quadtree_model.quadtree_snapwave_roughness.write()
    quadtree_model.config.write()

    qtrfile = quadtree_model.root.path / "sfincs.nc"
    fwfile = quadtree_model.config.get("snapwave_fwfile", abs_path=True)
    assert fwfile.is_file()
    with xr.open_dataset(qtrfile) as ds:
        assert "snapwave_fw" not in ds.data_vars
        assert "snapwave_fwig" not in ds.data_vars
    with xr.open_dataset(fwfile) as ds:
        n_face = quadtree_model.quadtree_grid.data.grid.n_face
        for name in ("snapwave_fw", "snapwave_fwig"):
            assert ds[name].dims == ("mesh2d_nFaces",)
            assert ds.sizes["mesh2d_nFaces"] == n_face

    mod1 = SfincsModel(root=quadtree_model.root.path, mode="r")
    mod1.config.read()
    assert mod1.config.get("snapwave_fwfile") == "snapwave_fw.nc"
    mod1.quadtree_snapwave_roughness.read()
    np.testing.assert_allclose(
        mod1.quadtree_grid.data["snapwave_fw"].values,
        quadtree_model.quadtree_grid.data["snapwave_fw"].values,
    )
