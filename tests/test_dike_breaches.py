"""Tests for the SfincsDikeBreaches component (TOML dike breach file, ``dkbfile``)."""

import tomllib

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point

# Two line locations inside the sfincs_test model region (the points of the
# drainage structures in tests/data/sfincs_test/sfincs.drn).
SRC_1 = (322021.9, 5045547.7)
SRC_2 = (322378.7, 5045133.8)
SRC_1_B = (319160.2, 5045262.2)
SRC_2_B = (319167.4, 5044976.8)

BREACH = dict(z_crest=5.0, z_min=1.0, B0=10.0, t0=3600.0)
RULES = [
    {"operation": "close", "when": "z2>4.0"},
    {"operation": "open", "when": "z1>3.0"},
]


def _lines(*pairs, **columns):
    """GeoDataFrame of lines in the model CRS of sfincs_test."""
    geoms = [LineString(points) for points in pairs]
    return gpd.GeoDataFrame(columns, geometry=geoms, crs=32633)


def test_create_write_read(model_config, tmp_path):
    """The file has the keys that SFINCS reads for ``type = "dike_breach"`` and
    reads back to the same data."""
    comp = model_config.dike_breaches
    comp.create(
        _lines((SRC_1, SRC_2), (SRC_1_B, SRC_2_B), name=["north_breach", ""]),
        t_breach=36000.0,
        dike_core=2,
        obs_1=[322000.0, 5045600.0],
        rules=RULES,
        **BREACH,
    )
    assert model_config.config.get("dkbfile") == "sfincs.dkb"
    # SFINCS requires a name
    assert comp.list_names == ["north_breach", "breach_002"]

    model_config.root.set(tmp_path, mode="r+")
    comp.write()
    written = comp.data.copy()
    with open(tmp_path / "sfincs.dkb", "rb") as f:
        entries = tomllib.load(f)["src_structure"]
    assert entries[0] == {
        "name": "north_breach",
        "type": "dike_breach",
        "src_1": list(SRC_1),
        "src_2": list(SRC_2),
        "obs_1": [322000.0, 5045600.0],  # no obs_2: SFINCS then uses src_2
        "z_crest": 5.0,
        "z_min": 1.0,
        "t_breach": 36000.0,
        "t0": 3600.0,
        "B0": 10.0,
        "dike_core": 2,
        "submergence_ratio": 0.667,
        "rule": RULES,  # in the given order
    }
    assert entries[1]["name"] == "breach_002"

    comp.clear()
    assert model_config.config.get("dkbfile") is None
    comp.read(tmp_path / "sfincs.dkb")
    read = comp.data
    assert list(read.columns) == list(written.columns)
    for col in read.columns.drop(["geometry", "rules", "name"]):
        np.testing.assert_array_equal(read[col].values, written[col].values)
    assert read["rules"].tolist() == [RULES, RULES]
    assert read.geometry.geom_equals(written.geometry).all()


def test_read_hand_written_file(model_config, tmp_path):
    """Optional keys get the defaults of SFINCS, the scalar rule keys of the first
    prototype are still read, and entries of another type are skipped."""
    pump = f"""
[[src_structure]]
name  = "a_pump"
type  = "pump"
src_1 = [{SRC_1_B[0]}, {SRC_1_B[1]}]
src_2 = [{SRC_2_B[0]}, {SRC_2_B[1]}]
q     = 1.0
"""
    breach = f"""
[[src_structure]]
name      = "north_breach"
type      = "dike_breach"
src_1     = [{SRC_1[0]}, {SRC_1[1]}]
src_2     = [{SRC_2[0]}, {SRC_2[1]}]
z_crest   = 5.0
z_min     = 1.0
t0        = 3600.0
B0        = 10.0
"""
    (tmp_path / "my.dkb").write_text(breach + 'rules_open = "z1>3.0"\n' + pump)
    comp = model_config.dike_breaches
    comp.read(tmp_path / "my.dkb")
    assert comp.list_names == ["north_breach"]
    row = comp.data.iloc[0]
    assert (row["t_breach"], row["dike_core"]) == (0.0, 1)
    assert row["submergence_ratio"] == 0.667
    assert row["rules"] == [{"operation": "open", "when": "z1>3.0"}]

    # a file without dike breaches empties the component
    (tmp_path / "pumps.dkb").write_text(pump)
    comp.read(tmp_path / "pumps.dkb")
    assert comp.nr_lines == 0

    # files that cannot be used
    bad = {
        "dike_core = 1.5\n": "dike_core",  # not rounded to a valid material
        '[src_structure.rule]\noperation = "open"\nwhen = "z1>1"\n': "must be a list",
    }
    for extra, message in bad.items():
        (tmp_path / "bad.dkb").write_text(breach + extra)
        with pytest.raises(ValueError, match=message):
            comp.read(tmp_path / "bad.dkb")
    (tmp_path / "bad.dkb").write_text(breach.replace("B0        = 10.0\n", ""))
    with pytest.raises(ValueError, match="has no 'B0'"):
        comp.read(tmp_path / "bad.dkb")
    (tmp_path / "bad.dkb").write_text("1.0 2.0 3.0 4.0 5\n")
    with pytest.raises(ValueError, match="not valid TOML"):
        comp.read(tmp_path / "bad.dkb")
    (tmp_path / "bad.dkb").write_text('[src_structure]\ntype = "dike_breach"\n')
    with pytest.raises(ValueError, match="array of tables"):
        comp.read(tmp_path / "bad.dkb")


def test_create_options(model_config):
    """Columns take precedence over arguments, the start can be a date, and the
    observation points one point for all or one per breach."""
    comp = model_config.dike_breaches
    own = [{"operation": "open", "when": "z1>0.5"}]
    tref = model_config.config.get("tref")
    start = tref.replace(hour=10)
    middle = (322200.0, 5045400.0)
    points = gpd.GeoDataFrame(
        geometry=[Point(322000.0, 5045600.0), Point(319100.0, 5045300.0)], crs=32633
    )
    source = _lines(
        (SRC_1, middle, SRC_2),
        (SRC_1_B, SRC_2_B),
        z_crest=[4.0, np.nan],
        B0=[pd.NA, 12.0],
        obs_2_x=[None, 319100.0],
        obs_2_y=[None, 5045300.0],
        rules=[own, None],
        t_breach=[start.strftime("%Y-%m-%d %H:%M:%S"), None],
    )
    comp.create(
        source,
        rules=RULES,
        t_breach=60,
        obs_1=points.to_crs(4326),
        obs_2=points.iloc[[0]],
        **BREACH,
    )
    data = comp.data.copy()
    # of a line with more points, the first and last are used
    assert list(data.geometry.iloc[0].coords) == [SRC_1, SRC_2]
    assert data["z_crest"].tolist() == [4.0, 5.0]  # no value: the argument
    assert data["B0"].tolist() == [10.0, 12.0]  # pd.NA is no value either
    assert data["rules"].tolist() == [own, RULES]
    assert data["t_breach"].tolist() == [(start - tref).total_seconds(), 60.0]
    np.testing.assert_allclose(data["obs_1_x"], [322000.0, 319100.0], atol=1e-3)
    # a row without a point in the columns gets the argument
    assert data["obs_2_x"].tolist() == [322000.0, 319100.0]
    assert data["obs_2_y"].tolist() == [5045600.0, 5045300.0]

    # the dike breaches of the component passed back in stay as they are
    comp.create(data.copy(), rules=None, z_crest=9.0, merge=False)
    assert comp.data["z_crest"].tolist() == [4.0, 5.0]
    assert comp.data["rules"].tolist() == [own, RULES]

    # observation points in columns are in the model CRS, also when the lines
    # are not: they are not reprojected
    line = _lines((SRC_1, SRC_2), obs_1_x=[322000.0], obs_1_y=[5045600.0])
    comp.create(line.to_crs(4326), merge=False, **BREACH)
    assert comp.data.at[0, "obs_1_x"] == 322000.0
    assert comp.data.at[0, "obs_1_y"] == 5045600.0


def test_create_checks_the_input(model_config):
    comp = model_config.dike_breaches
    line = _lines((SRC_1, SRC_2))
    with pytest.raises(ValueError, match="z_min, t0 must be given"):
        comp.create(line, z_crest=5.0, B0=10.0)
    bad = [
        (dict(z_min=6.0), "z_min"),
        (dict(B0=0.0), "B0 must be larger than 0"),
        (dict(t0=0.0), "t0 must be larger than 0"),
        (dict(dike_core=3), "dike_core"),
        (dict(dike_core=1.5), "dike_core"),
        (dict(submergence_ratio=1.5), "submergence_ratio"),
        (dict(rules=[{"operation": "explode", "when": "z1>1"}]), "Rule 1"),
        (dict(rules=[{"operation": "open"}]), "Rule 1"),
        (dict(rules=["open when z1>1"]), "Rule 1"),
        (dict(rules={"operation": "open", "when": "z1>1"}), "must be a list"),
        (dict(obs_1=_lines((SRC_1, SRC_2))), "Point"),
    ]
    for change, message in bad:
        with pytest.raises(ValueError, match=message):
            comp.create(line, **{**BREACH, **change})
    with pytest.raises(ValueError, match="only one of obs_1_x and obs_1_y"):
        comp.create(_lines((SRC_1, SRC_2), obs_1_x=[322000.0]), **BREACH)
    with pytest.raises(TypeError, match="t_breach"):
        comp.create(line, t_breach=[1], **BREACH)
    assert comp.nr_lines == 0

    # set(): the required columns, and breaches without both end points in the
    # model are dropped
    with pytest.raises(ValueError, match="need the columns z_crest"):
        comp.set(line)
    two = {k: [v, v] for k, v in BREACH.items()}
    one = {k: [v] for k, v in BREACH.items()}
    outside = ((0.0, 0.0), (10.0, 10.0))
    with pytest.raises(ValueError, match="None of the dike breaches"):
        comp.set(_lines(outside, outside, **two))
    with pytest.raises(ValueError, match="only one of obs_2_x and obs_2_y"):
        comp.set(_lines((SRC_1, SRC_2), obs_2_y=[5045600.0], **one))
    # SFINCS skips a breach with an end point outside of the model
    crossing = (SRC_1, (0.0, 0.0))
    with pytest.raises(ValueError, match="None of the dike breaches"):
        comp.set(_lines(crossing, **one))
    gdf = _lines((SRC_1, SRC_2), crossing, name=["in", "out"], **two)
    gdf.index = [7, 8]
    comp.set(gdf)
    assert comp.list_names == ["in"]
    assert list(comp.data.index) == [0]  # the index labels are not kept
    assert comp.data.at[0, "dike_core"] == 1  # optional columns are filled in


def test_edit_and_model_round_trip(model, tmp_path):
    """Merge, delete and clear; and dike breaches are written and read with the
    model, next to the drainage structures."""
    from hydromt_sfincs import SfincsModel

    comp = model.dike_breaches
    comp.create(_lines((SRC_1, SRC_2), name=["a"]), rules=RULES, **BREACH)
    comp.create(_lines((SRC_1_B, SRC_2_B), name=["b"]), **BREACH)
    assert comp.list_names == ["a", "b"]
    comp.delete(1)
    assert comp.list_names == ["a"]
    with pytest.raises(ValueError, match="index range"):
        comp.delete(3)

    model.root.set(tmp_path, mode="w+")
    model.write()
    assert "dkbfile" in (tmp_path / "sfincs.inp").read_text()
    assert (tmp_path / "gis" / "dkb.geojson").exists()

    mod = SfincsModel(root=str(tmp_path), mode="r")
    mod.read()
    assert mod.dike_breaches.list_names == ["a"]
    assert mod.dike_breaches.data.at[0, "rules"] == RULES
    assert mod.drainage_structures.nr_lines == model.drainage_structures.nr_lines

    # nothing is written without dike breaches
    mod.dike_breaches.clear()
    assert mod.config.get("dkbfile") is None
    mod.root.set(tmp_path / "empty", mode="w+")
    mod.dike_breaches.write()
    assert not (tmp_path / "empty" / "sfincs.dkb").exists()
