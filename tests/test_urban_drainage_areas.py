"""Tests for the SfincsUrbanDrainageAreas component."""

import shutil
import tomllib

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Polygon

from hydromt_sfincs import SfincsModel

from .conftest import TESTMODELDIR

# ---------------------------------------------------------------------------
# Fixtures — synthetic zones in the Charleston-like test region
# ---------------------------------------------------------------------------


def _square(x0: float, y0: float, size: float) -> Polygon:
    return Polygon(
        [
            (x0, y0),
            (x0 + size, y0),
            (x0 + size, y0 + size),
            (x0, y0 + size),
            (x0, y0),
        ]
    )


@pytest.fixture
def zones_gdf(model_config):
    """Two zones (one piped_drainage, one injection_well) inside the model region."""
    region = model_config.region
    minx, miny, maxx, maxy = region.total_bounds
    dx = (maxx - minx) / 10.0
    dy = (maxy - miny) / 10.0
    poly_a = _square(minx + 2 * dx, miny + 2 * dy, dx)
    poly_b = _square(minx + 5 * dx, miny + 5 * dy, dx)

    data = {
        "name": ["downtown", "north_well_field"],
        "type": ["piped_drainage", "injection_well"],
        "polygon_file": ["sfincs.pol", "sfincs.pol"],
        "outfall_x": [minx + 3 * dx, np.nan],
        "outfall_y": [miny + 3 * dy, np.nan],
        "design_precip": [20.0, np.nan],
        "max_outfall_rate": [np.nan, np.nan],
        "injection_rate": [np.nan, 0.5],
        "maximum_capacity": [np.nan, 5000.0],
        "h_threshold": [0.02, 0.0],
        "check_valve": [True, False],
        "include_outfall": [True, True],
        "dh_design_min": [0.1, 0.1],
    }
    return gpd.GeoDataFrame(data, geometry=[poly_a, poly_b], crs=model_config.crs)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_urban_drainage_areas_io(model_config, zones_gdf, tmp_path):
    """Round-trip set → write → read → compare."""
    model_config.urban_drainage_areas.set(zones_gdf, merge=False)

    # Switch root to a writable tmp path.
    model_config.root.set(tmp_path, mode="r+")

    urb_file = tmp_path / "sfincs.urb"
    model_config.urban_drainage_areas.write(filename=urb_file)

    # Files on disk.
    assert urb_file.exists()
    assert (tmp_path / "sfincs.pol").exists()

    # urbfile made it into the config.
    assert model_config.config.get("urbfile") == "sfincs.urb"

    # TOML structure matches the schema.
    with open(urb_file, "rb") as f:
        doc = tomllib.load(f)
    zones = doc["urban_drainage_zone"]
    assert len(zones) == 2
    piped = next(z for z in zones if z["type"] == "piped_drainage")
    well = next(z for z in zones if z["type"] == "injection_well")
    # piped: full set of piped keys, and NOT the injection-well-only keys.
    # design_precip XOR max_outfall_rate — the user supplied design_precip.
    for k in (
        "outfall",
        "design_precip",
        "dh_design_min",
        "include_outfall",
        "check_valve",
        "h_threshold",
    ):
        assert k in piped
    # outfall is emitted as a 2-element [x, y] array.
    assert isinstance(piped["outfall"], list)
    assert len(piped["outfall"]) == 2
    assert "max_outfall_rate" not in piped
    assert "injection_rate" not in piped
    assert "maximum_capacity" not in piped
    # well: injection-well keys only, no piped-only keys.
    for k in ("injection_rate", "maximum_capacity", "h_threshold"):
        assert k in well
    for k in (
        "design_precip",
        "max_outfall_rate",
        "outfall",
        "check_valve",
        "include_outfall",
        "dh_design_min",
    ):
        assert k not in well

    # Read back and compare essential fields.
    model_config.urban_drainage_areas.clear()
    model_config.urban_drainage_areas.read(filename=urb_file)
    gdf1 = model_config.urban_drainage_areas.data

    assert len(gdf1) == 2
    assert set(gdf1["name"]) == {"downtown", "north_well_field"}
    row_piped = gdf1[gdf1["type"] == "piped_drainage"].iloc[0]
    assert row_piped["design_precip"] == pytest.approx(20.0)
    assert bool(row_piped["check_valve"]) is True
    row_well = gdf1[gdf1["type"] == "injection_well"].iloc[0]
    assert row_well["injection_rate"] == pytest.approx(0.5)
    assert row_well["maximum_capacity"] == pytest.approx(5000.0)


def test_urban_drainage_areas_validation(model_config, zones_gdf):
    """Invalid input should raise before anything is written."""
    bad = zones_gdf.copy()
    bad.loc[bad["type"] == "piped_drainage", "design_precip"] = np.nan
    bad.loc[bad["type"] == "piped_drainage", "max_outfall_rate"] = np.nan
    with pytest.raises(ValueError, match="design_precip"):
        model_config.urban_drainage_areas.set(bad, merge=False)

    both = zones_gdf.copy()
    both.loc[both["type"] == "piped_drainage", "max_outfall_rate"] = 6.0
    with pytest.raises(ValueError, match="only one"):
        model_config.urban_drainage_areas.set(both, merge=False)

    dup = zones_gdf.copy()
    dup.loc[:, "name"] = "downtown"
    with pytest.raises(ValueError, match="Duplicate"):
        model_config.urban_drainage_areas.set(dup, merge=False)

    wrong_type = zones_gdf.copy()
    wrong_type.loc[:, "type"] = "bogus"
    with pytest.raises(ValueError, match="Invalid type"):
        model_config.urban_drainage_areas.set(wrong_type, merge=False)


def test_urban_drainage_areas_shared_polygon_file(model_config, zones_gdf, tmp_path):
    """Zones sharing a polygon_file end up in the same polygon file."""
    model_config.urban_drainage_areas.set(zones_gdf, merge=False)
    model_config.root.set(tmp_path, mode="r+")
    model_config.urban_drainage_areas.write(filename=tmp_path / "sfincs.urb")

    pol = tmp_path / "sfincs.pol"
    text = pol.read_text()
    # Both zone names appear as polygon headers in the same file.
    assert "downtown" in text
    assert "north_well_field" in text
    # Only one polygon file (no per-zone files were generated by accident).
    pol_files = list(tmp_path.glob("*.pol"))
    assert len(pol_files) == 1


def test_urban_drainage_areas_delete_clear(model_config, zones_gdf):
    """delete() drops a row, clear() empties the component."""
    model_config.urban_drainage_areas.set(zones_gdf, merge=False)
    assert model_config.urban_drainage_areas.nr_areas == 2

    model_config.urban_drainage_areas.delete(index=[0])
    assert model_config.urban_drainage_areas.nr_areas == 1
    assert model_config.urban_drainage_areas.data["name"].iloc[0] == "north_well_field"

    with pytest.raises(ValueError):
        model_config.urban_drainage_areas.delete(index=[42])

    model_config.urban_drainage_areas.clear()
    assert model_config.urban_drainage_areas.data.empty
    assert model_config.config.get("urbfile") is None


def test_urban_drainage_areas_required_fields(model_config, zones_gdf):
    """The fields SFINCS requires for a zone's type are not filled with defaults."""
    for column in ("injection_rate", "maximum_capacity"):
        bad = zones_gdf.copy()
        bad.loc[bad["type"] == "injection_well", column] = np.nan
        with pytest.raises(ValueError, match=column):
            model_config.urban_drainage_areas.set(bad, merge=False)

    no_outfall = zones_gdf.copy()
    no_outfall.loc[no_outfall["type"] == "piped_drainage", "outfall_x"] = np.nan
    with pytest.raises(ValueError, match="outfall_x"):
        model_config.urban_drainage_areas.set(no_outfall, merge=False)
    # ... unless the zone has no outfall
    no_outfall.loc[no_outfall["type"] == "piped_drainage", "include_outfall"] = False
    model_config.urban_drainage_areas.set(no_outfall, merge=False)
    assert model_config.urban_drainage_areas.nr_areas == 2


def test_urban_drainage_areas_outfall_written_only_when_included(
    model_config, zones_gdf, tmp_path
):
    gdf = zones_gdf.copy()
    gdf.loc[gdf["type"] == "piped_drainage", "include_outfall"] = False
    model_config.root.set(tmp_path, mode="w+")
    model_config.urban_drainage_areas.set(gdf, merge=False)
    model_config.config.set("urbfile", "sfincs.urb")
    model_config.urban_drainage_areas.write()
    with open(tmp_path / "sfincs.urb", "rb") as f:
        zones = {z["name"]: z for z in tomllib.load(f)["urban_drainage_zone"]}
    assert "outfall" not in zones["downtown"]
    assert zones["downtown"]["include_outfall"] is False
    assert "outfall" not in zones["north_well_field"]

    gdf.loc[gdf["type"] == "piped_drainage", "include_outfall"] = True
    model_config.urban_drainage_areas.set(gdf, merge=False)
    model_config.urban_drainage_areas.write()
    with open(tmp_path / "sfincs.urb", "rb") as f:
        zones = {z["name"]: z for z in tomllib.load(f)["urban_drainage_zone"]}
    assert len(zones["downtown"]["outfall"]) == 2


def test_urban_drainage_areas_rejects_holes(model_config, zones_gdf):
    gdf = zones_gdf.copy()
    outer = gdf.geometry.iloc[0]
    hole = outer.buffer(-0.25 * (outer.bounds[2] - outer.bounds[0]))
    gdf.loc[gdf.index[0], "geometry"] = Polygon(
        outer.exterior.coords, [hole.exterior.coords]
    )
    with pytest.raises(ValueError, match="holes"):
        model_config.urban_drainage_areas.set(gdf, merge=False)


def test_urban_drainage_areas_merge_rejects_existing_name(model_config, zones_gdf):
    comp = model_config.urban_drainage_areas
    comp.set(zones_gdf.iloc[[0]], merge=False)
    with pytest.raises(ValueError, match="already in use"):
        comp.set(zones_gdf.iloc[[0]], merge=True)
    comp.set(zones_gdf.iloc[[1]], merge=True)
    assert comp.list_names == ["downtown", "north_well_field"]


def test_urban_drainage_areas_create(model_config, zones_gdf):
    """create(): zones from a GeoDataFrame in another CRS, without name and
    polygon_file columns; sets urbfile and the polygon file itself."""
    comp = model_config.urban_drainage_areas
    source = zones_gdf.drop(columns=["name", "polygon_file"]).to_crs(4326)
    assert model_config.config.get("urbfile") is None

    comp.create(source)

    data = comp.data
    assert data.crs == model_config.crs
    assert comp.nr_areas == 2
    assert list(data["name"]) == ["urb_0001", "urb_0002"]
    assert set(data["polygon_file"]) == {"sfincs.pol"}
    assert list(data["type"]) == ["piped_drainage", "injection_well"]
    assert model_config.config.get("urbfile") == "sfincs.urb"
    # the piped zone keeps its outfall (given in the model CRS) and settings
    assert data["outfall_x"].iloc[0] == pytest.approx(zones_gdf["outfall_x"].iloc[0])
    assert data["design_precip"].iloc[0] == 20.0
    # the polygons are back in the model CRS
    assert (
        data.geometry.iloc[0].centroid.distance(zones_gdf.geometry.iloc[0].centroid)
        < 1.0
    )

    with pytest.raises(ValueError, match="'type' column"):
        comp.create(source.drop(columns=["type"]), merge=False)


def test_urban_drainage_areas_may_reach_beyond_the_domain(model_config, zones_gdf):
    """A zone that crosses the edge of the grid is kept, one outside it is not."""
    minx, miny, maxx, maxy = model_config.region.total_bounds
    size = (maxx - minx) / 10.0
    crossing = zones_gdf.iloc[[0]].copy()
    crossing.geometry = [_square(minx - size / 2, miny + 2 * size, size)]
    outside = zones_gdf.iloc[[1]].copy()
    outside.geometry = [_square(minx - 3 * size, miny, size)]

    comp = model_config.urban_drainage_areas
    comp.set(gpd.pd.concat([crossing, outside], ignore_index=True), merge=False)
    assert list(comp.data["name"]) == ["downtown"]
    with pytest.raises(ValueError, match="overlap the model domain"):
        comp.set(outside, merge=False)


def test_urban_drainage_areas_create_per_type(model_config, zones_gdf):
    """create_piped_drainage / create_injection_well: plain polygons with the
    settings as arguments; two calls in a row; a column value goes first."""
    comp = model_config.urban_drainage_areas
    polygons = zones_gdf[["geometry"]]
    x, y = zones_gdf["outfall_x"].iloc[0], zones_gdf["outfall_y"].iloc[0]

    comp.create_piped_drainage(polygons.iloc[[0]], design_precip=20.0, outfall=(x, y))
    comp.create_injection_well(
        polygons.iloc[[1]], injection_rate=0.5, maximum_capacity=5000.0
    )

    data = comp.data
    # the second call adds to the first, with a name that is not in use yet
    assert list(data["name"]) == ["urb_0001", "urb_0002"]
    assert list(data["type"]) == ["piped_drainage", "injection_well"]
    assert set(data["polygon_file"]) == {"sfincs.pol"}
    assert model_config.config.get("urbfile") == "sfincs.urb"
    assert data["design_precip"].iloc[0] == 20.0
    assert data["outfall_x"].iloc[0] == pytest.approx(x)
    assert data["injection_rate"].iloc[1] == 0.5
    # settings that were not given get the SFINCS default
    assert data["h_threshold"].tolist() == [0.0, 0.0]

    # per area: a value in a column goes before the argument, and a zone with
    # max_outfall_rate does not get the design_precip of the call as well
    source = polygons.copy()
    source["design_precip"] = [5.0, np.nan]
    source["max_outfall_rate"] = [np.nan, 2.0]
    comp.create_piped_drainage(
        source, design_precip=20.0, include_outfall=False, merge=False
    )
    assert comp.data["design_precip"].iloc[0] == 5.0
    assert np.isnan(comp.data["design_precip"].iloc[1])
    assert comp.data["max_outfall_rate"].iloc[1] == 2.0

    # the required settings are still checked
    with pytest.raises(ValueError, match="injection_rate"):
        comp.create_injection_well(polygons, maximum_capacity=5000.0, merge=False)


def test_urban_drainage_areas_boolean_values(model_config, zones_gdf):
    """Text booleans are read by their meaning; anything else is refused."""
    comp = model_config.urban_drainage_areas
    gdf = zones_gdf.copy()
    gdf["check_valve"] = ["False", "true"]
    gdf["include_outfall"] = ["0", "yes"]
    comp.set(gdf, merge=False)
    assert comp.data["check_valve"].tolist() == [False, True]
    assert comp.data["include_outfall"].tolist() == [False, True]
    assert comp.data["check_valve"].dtype == bool

    gdf["check_valve"] = ["maybe", "true"]
    with pytest.raises(ValueError, match="check_valve"):
        comp.set(gdf, merge=False)


def test_urban_drainage_areas_existing_areas_are_kept(zones_gdf, tmp_path):
    """Adding an area to an existing model, without looking at the component
    first, keeps the areas that are in the urb file."""
    root = tmp_path / "model"
    shutil.copytree(TESTMODELDIR, root)

    def open_model() -> SfincsModel:
        mod = SfincsModel(root=str(root), mode="r+")
        mod.config.read()
        return mod

    mod = open_model()
    mod.urban_drainage_areas.set(zones_gdf.iloc[[0]], merge=False)
    mod.urban_drainage_areas.write()
    mod.config.write()

    # open the model again and add an area right away
    mod = open_model()
    mod.urban_drainage_areas.set(zones_gdf.iloc[[1]], merge=True)
    assert mod.urban_drainage_areas.list_names == ["downtown", "north_well_field"]
