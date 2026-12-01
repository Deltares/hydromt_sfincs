"""Tests for the SfincsDikeBreaches component (TOML dike breach file, ``dkbfile``)."""

import json
import tomllib
from datetime import datetime

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point

# Two line locations inside the sfincs_test model region (the points of the
# drainage structures in tests/data/sfincs_test/sfincs.drn).
SRC_1 = (322021.9, 5045547.7)
SRC_2 = (322378.7, 5045133.8)
SRC_1_B = (319160.2, 5045262.2)
SRC_2_B = (319167.4, 5044976.8)

BREACH = dict(z_crest=5.0, z_min=1.0, B0=10.0, t0=3600.0)


def _lines(*pairs, **columns):
    """GeoDataFrame of lines in the model CRS of sfincs_test."""
    geoms = [LineString(points) for points in pairs]
    return gpd.GeoDataFrame(columns, geometry=geoms, crs=32633)


def _read_toml(path):
    with open(path, "rb") as f:
        return tomllib.load(f)["src_structure"]


def test_create_and_write_the_example_of_the_sfincs_manual(model_config, tmp_path):
    """The file has the keys that SFINCS reads for ``type = "dike_breach"``."""
    comp = model_config.dike_breaches
    comp.create(
        _lines((SRC_1, SRC_2), name=["north_breach"]),
        t_breach=36000.0,
        dike_core=2,
        **BREACH,
    )
    assert model_config.config.get("dkbfile") == "sfincs.dkb"
    assert comp.nr_lines == 1
    assert comp.list_names == ["north_breach"]

    model_config.root.set(tmp_path, mode="w+")
    comp.write()
    (entry,) = _read_toml(tmp_path / "sfincs.dkb")
    assert entry == {
        "name": "north_breach",
        "type": "dike_breach",
        "src_1": list(SRC_1),
        "src_2": list(SRC_2),
        "z_crest": 5.0,
        "z_min": 1.0,
        "t_breach": 36000.0,
        "t0": 3600.0,
        "B0": 10.0,
        "dike_core": 2,
        "submergence_ratio": 0.667,
    }
    # no drainage structures file is involved
    assert not (tmp_path / "sfincs.drn").exists()


def test_round_trip_with_obs_points_and_rules(model_config, tmp_path):
    rules = [
        {"operation": "close", "when": "z2>4.0"},
        {"operation": "open", "when": "z1>3.0"},
        {"operation": "hold", "when": "z1>2.5"},
    ]
    comp = model_config.dike_breaches
    comp.create(
        _lines((SRC_1, SRC_2), (SRC_1_B, SRC_2_B), name=["a", "b"]),
        t_breach=7200,
        submergence_ratio=0.5,
        obs_1=[322000.0, 5045600.0],
        rules=rules,
        **BREACH,
    )
    model_config.root.set(tmp_path, mode="r+")
    comp.write()
    written = comp.data.copy()

    entries = _read_toml(tmp_path / "sfincs.dkb")
    assert [e["name"] for e in entries] == ["a", "b"]
    assert entries[0]["obs_1"] == [322000.0, 5045600.0]
    assert "obs_2" not in entries[0]  # SFINCS then uses src_2
    assert entries[0]["rule"] == rules  # in the given order
    assert entries[0]["submergence_ratio"] == 0.5

    comp.clear()
    assert model_config.config.get("dkbfile") is None
    comp.read(tmp_path / "sfincs.dkb")
    read = comp.data
    assert list(read.columns) == list(written.columns)
    for col in read.columns.drop(["geometry", "rules"]):
        np.testing.assert_array_equal(read[col].values, written[col].values)
    assert read["rules"].tolist() == [rules, rules]
    assert read.geometry.geom_equals(written.geometry).all()
    assert np.isnan(read["obs_2_x"]).all()


def test_read_file_of_the_sfincs_manual(model_config, tmp_path):
    """A hand-written file: optional keys get the defaults of SFINCS, and the
    scalar rule keys of the first prototype are still read."""
    (tmp_path / "my.dkb").write_text(
        f"""
[[src_structure]]
name      = "north_breach"
type      = "dike_breach"
src_1     = [{SRC_1[0]}, {SRC_1[1]}]
src_2     = [{SRC_2[0]}, {SRC_2[1]}]
z_crest   = 5.0
z_min     = 1.0
t_breach  = 36000.0
t0        = 3600.0
B0        = 10.0
rules_open = "z1>3.0"

[[src_structure]]
name  = "a_pump"
type  = "pump"
src_1 = [{SRC_1_B[0]}, {SRC_1_B[1]}]
src_2 = [{SRC_2_B[0]}, {SRC_2_B[1]}]
q     = 1.0
"""
    )
    comp = model_config.dike_breaches
    comp.read(tmp_path / "my.dkb")
    assert comp.nr_lines == 1  # the pump is skipped
    row = comp.data.iloc[0]
    assert row["dike_core"] == 1
    assert row["submergence_ratio"] == 0.667
    assert row["rules"] == [{"operation": "open", "when": "z1>3.0"}]

    (tmp_path / "bad.dkb").write_text(
        '[[src_structure]]\nname = "x"\ntype = "dike_breach"\nsrc_1 = [0.0, 0.0]\n'
    )
    with pytest.raises(ValueError, match="has no 'src_2'"):
        comp.read(tmp_path / "bad.dkb")
    (tmp_path / "no_toml.dkb").write_text("1.0 2.0 3.0 4.0 5\n")
    with pytest.raises(ValueError, match="not valid TOML"):
        comp.read(tmp_path / "no_toml.dkb")
    with pytest.raises(FileNotFoundError):
        comp.read(tmp_path / "missing.dkb")


def test_create_requires_the_breach_parameters(model_config):
    comp = model_config.dike_breaches
    with pytest.raises(ValueError, match="z_min, t0 must be given"):
        comp.create(_lines((SRC_1, SRC_2)), z_crest=5.0, B0=10.0)
    # ... as argument or as column
    comp.create(_lines((SRC_1, SRC_2), z_min=[1.5], t0=[600.0]), z_crest=5.0, B0=10.0)
    assert comp.data.at[0, "z_min"] == 1.5
    assert comp.data.at[0, "t0"] == 600.0


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(z_min=6.0), "z_min"),
        (dict(B0=0.0), "B0 must be larger than 0"),
        (dict(t0=0.0), "t0 must be larger than 0"),
        (dict(dike_core=3), "dike_core"),
        (dict(submergence_ratio=1.5), "submergence_ratio"),
        (dict(rules=[{"operation": "explode", "when": "z1>1"}]), "Rule 1"),
        (dict(rules=[{"operation": "open"}]), "Rule 1"),
    ],
)
def test_create_checks_the_values(model_config, change, message):
    with pytest.raises(ValueError, match=message):
        model_config.dike_breaches.create(
            _lines((SRC_1, SRC_2)), **{**BREACH, **change}
        )


def test_create_columns_take_precedence(model_config):
    own = [{"operation": "open", "when": "z1>0.5"}]
    arg = [{"operation": "close", "when": "z1>2.0"}]
    source = _lines(
        (SRC_1, SRC_2),
        (SRC_1_B, SRC_2_B),
        name=["a", "b"],
        z_crest=[4.0, np.nan],
        dike_core=[2, 1],
        rules=[own, None],
        obs_2_x=[322400.0, np.nan],
        obs_2_y=[5045100.0, np.nan],
    )
    comp = model_config.dike_breaches
    comp.create(source, rules=arg, **BREACH)
    data = comp.data
    assert data["z_crest"].tolist() == [4.0, 5.0]  # no value: the argument
    assert data["dike_core"].tolist() == [2, 1]
    assert data["rules"].tolist() == [own, arg]
    assert data.at[0, "obs_2_x"] == 322400.0
    assert np.isnan(data.at[1, "obs_2_x"])

    # the dike breaches of the component passed back in stay as they are, also
    # with the rules as the JSON string of the gis file
    before = data.copy()
    comp.create(before.copy(), rules=arg, z_crest=9.0, merge=False)
    assert comp.data["z_crest"].tolist() == [4.0, 5.0]
    assert comp.data["rules"].tolist() == [own, arg]
    as_gis = before.copy()
    as_gis["rules"] = [json.dumps(r) for r in as_gis["rules"]]
    comp.create(as_gis, merge=False)
    assert comp.data["rules"].tolist() == [own, arg]


def test_create_t_breach_as_date(model_config):
    comp = model_config.dike_breaches
    tref = model_config.config.get("tref")
    assert isinstance(tref, datetime)
    start = tref.replace(hour=10)
    seconds = (start - tref).total_seconds()

    comp.create(_lines((SRC_1, SRC_2)), t_breach=start, merge=False, **BREACH)
    assert comp.data.at[0, "t_breach"] == seconds
    text = start.strftime("%Y-%m-%d %H:%M:%S")
    comp.create(_lines((SRC_1, SRC_2)), t_breach=text, merge=False, **BREACH)
    assert comp.data.at[0, "t_breach"] == seconds
    # per breach, in a column
    comp.create(
        _lines((SRC_1, SRC_2), (SRC_1_B, SRC_2_B), t_breach=[text, None]),
        t_breach=60,
        merge=False,
        **BREACH,
    )
    assert comp.data["t_breach"].tolist() == [seconds, 60.0]

    with pytest.raises(TypeError, match="t_breach"):
        comp.create(_lines((SRC_1, SRC_2)), t_breach=[1], merge=False, **BREACH)


def test_create_obs_points(model_config):
    comp = model_config.dike_breaches
    lines = _lines((SRC_1, SRC_2), (SRC_1_B, SRC_2_B))
    points = gpd.GeoDataFrame(
        geometry=[Point(322000.0, 5045600.0), Point(319100.0, 5045300.0)], crs=32633
    )
    # one point per breach, in another CRS
    comp.create(lines, obs_1=points.to_crs(4326), merge=False, **BREACH)
    np.testing.assert_allclose(comp.data["obs_1_x"], [322000.0, 319100.0], atol=1e-3)
    np.testing.assert_allclose(comp.data["obs_1_y"], [5045600.0, 5045300.0], atol=1e-3)
    # one point for all
    comp.create(lines, obs_2=points.iloc[[0]], merge=False, **BREACH)
    assert comp.data["obs_2_x"].tolist() == [322000.0, 322000.0]

    with pytest.raises(ValueError, match="2 dike"):
        comp.create(lines, obs_1=points.iloc[[0, 1, 0]], merge=False, **BREACH)
    with pytest.raises(ValueError, match="Point"):
        comp.create(lines, obs_1=lines, merge=False, **BREACH)
    with pytest.raises(TypeError, match="obs_1/obs_2"):
        comp.create(lines, obs_1=5.0, merge=False, **BREACH)


def test_create_uses_first_and_last_point_and_default_names(model_config, tmp_path):
    middle = (322200.0, 5045400.0)
    comp = model_config.dike_breaches
    comp.create(_lines((SRC_1, middle, SRC_2), (SRC_1_B, SRC_2_B)), **BREACH)
    assert list(comp.data.geometry.iloc[0].coords) == [SRC_1, SRC_2]
    # SFINCS requires a name
    assert comp.list_names == ["breach_001", "breach_002"]
    model_config.root.set(tmp_path, mode="w+")
    comp.write()
    assert [e["name"] for e in _read_toml(tmp_path / "sfincs.dkb")] == comp.list_names


def test_set_merge_delete_clear(model_config):
    comp = model_config.dike_breaches
    assert comp.nr_lines == 0
    assert comp.list_names == []

    # set() fills in the optional columns and does not keep the index labels
    gdf = _lines((SRC_1, SRC_2), name=["a"], **{k: [v] for k, v in BREACH.items()})
    gdf.index = [7]
    comp.set(gdf)
    assert list(comp.data.index) == [0]
    assert comp.data.at[0, "dike_core"] == 1
    assert comp.data.at[0, "rules"] == []

    comp.create(_lines((SRC_1_B, SRC_2_B), name=["b"]), **BREACH)
    assert comp.list_names == ["a", "b"]
    assert list(comp.data.index) == [0, 1]

    comp.delete(0)
    assert comp.list_names == ["b"]
    with pytest.raises(ValueError, match="index range"):
        comp.delete(3)
    comp.delete([0])
    assert comp.data.empty
    assert model_config.config.get("dkbfile") is None

    comp.create(_lines((SRC_1, SRC_2)), **BREACH)
    comp.clear()
    assert comp.data.empty
    assert model_config.config.get("dkbfile") is None


def test_set_checks_the_input(model_config):
    comp = model_config.dike_breaches
    columns = {k: [v] for k, v in BREACH.items()}
    with pytest.raises(ValueError, match="need the columns z_crest"):
        comp.set(_lines((SRC_1, SRC_2)))
    with pytest.raises(ValueError, match="CRS"):
        comp.set(_lines((SRC_1, SRC_2), **columns).to_crs(4326))
    with pytest.raises(ValueError, match="LineString"):
        points = gpd.GeoDataFrame(columns, geometry=[Point(SRC_1)], crs=32633)
        comp.set(points)
    with pytest.raises(ValueError, match="None of the dike breaches"):
        comp.set(_lines(((0.0, 0.0), (10.0, 10.0)), **columns))
    # a breach outside of the model is dropped
    two = {k: [v, v] for k, v in BREACH.items()}
    comp.set(
        _lines((SRC_1, SRC_2), ((0.0, 0.0), (10.0, 10.0)), name=["in", "out"], **two)
    )
    assert comp.list_names == ["in"]


def test_write_gis_and_model_round_trip(model, tmp_path):
    """Dike breaches are written and read with the model, next to the drainage
    structures."""
    from hydromt_sfincs import SfincsModel

    rules = [{"operation": "open", "when": "z1>3.0"}]
    model.dike_breaches.create(
        _lines((SRC_1, SRC_2), name=["a"]), rules=rules, **BREACH
    )
    model.root.set(tmp_path, mode="w+")
    model.write()
    assert (tmp_path / "sfincs.dkb").exists()
    assert "dkbfile" in (tmp_path / "sfincs.inp").read_text()
    gis = gpd.read_file(tmp_path / "gis" / "dkb.geojson")
    stored = gis.at[0, "rules"]  # a JSON string, which some readers parse
    assert (json.loads(stored) if isinstance(stored, str) else list(stored)) == rules

    mod = SfincsModel(root=str(tmp_path), mode="r")
    mod.read()
    assert mod.dike_breaches.list_names == ["a"]
    assert mod.dike_breaches.data.at[0, "rules"] == rules
    assert mod.drainage_structures.nr_lines == model.drainage_structures.nr_lines

    # nothing is written without dike breaches
    mod.dike_breaches.clear()
    other = tmp_path / "empty"
    mod.root.set(other, mode="w+")
    mod.dike_breaches.write()
    assert not (other / "sfincs.dkb").exists()


def test_read_file_without_dike_breaches_empties_the_component(model_config, tmp_path):
    comp = model_config.dike_breaches
    comp.create(_lines((SRC_1, SRC_2)), **BREACH)
    assert comp.nr_lines == 1
    (tmp_path / "pumps.dkb").write_text(
        f"""
[[src_structure]]
name  = "a_pump"
type  = "pump"
src_1 = [{SRC_1[0]}, {SRC_1[1]}]
src_2 = [{SRC_2[0]}, {SRC_2[1]}]
q     = 1.0
"""
    )
    comp.read(tmp_path / "pumps.dkb")
    assert comp.nr_lines == 0


@pytest.mark.parametrize("core", [1.5, 2.9, "sand", True])
def test_dike_core_must_be_1_or_2(model_config, tmp_path, core):
    """A value like 1.5 is not rounded to a valid material."""
    comp = model_config.dike_breaches
    with pytest.raises(ValueError, match="dike_core"):
        comp.create(_lines((SRC_1, SRC_2)), dike_core=core, **BREACH)
    with pytest.raises(ValueError, match="dike_core"):
        comp.create(_lines((SRC_1, SRC_2), dike_core=[core]), **BREACH)

    # a whole number is fine, also as a float, and is stored as an integer
    comp.create(_lines((SRC_1, SRC_2)), dike_core=2.0, **BREACH)
    assert comp.data["dike_core"].tolist() == [2]
    assert isinstance(comp.data["dike_core"].tolist()[0], int)

    value = f'"{core}"' if isinstance(core, str) else str(core).lower()
    (tmp_path / "my.dkb").write_text(
        f"""
[[src_structure]]
name      = "north_breach"
type      = "dike_breach"
src_1     = [{SRC_1[0]}, {SRC_1[1]}]
src_2     = [{SRC_2[0]}, {SRC_2[1]}]
z_crest   = 5.0
z_min     = 1.0
t0        = 3600.0
B0        = 10.0
dike_core = {value}
"""
    )
    with pytest.raises(ValueError, match="dike_core"):
        comp.read(tmp_path / "my.dkb")


@pytest.mark.parametrize(
    "rules, message",
    [
        ({"operation": "open", "when": "z1>1"}, "must be a list"),
        ("open when z1>1", "must be a list"),
        ([None], "Rule 1"),
        (["open when z1>1"], "Rule 1"),
        ([{"operation": "open", "when": "z1>1"}, 5], "Rule 2"),
    ],
)
def test_rules_of_another_shape_are_rejected(model_config, tmp_path, rules, message):
    comp = model_config.dike_breaches
    with pytest.raises(ValueError, match=message):
        comp.create(_lines((SRC_1, SRC_2)), rules=rules, **BREACH)
    columns = {k: [v] for k, v in BREACH.items()}
    with pytest.raises(ValueError, match=message):
        comp.set(_lines((SRC_1, SRC_2), rules=[rules], **columns))
    assert comp.nr_lines == 0

    # in a file: one rule table instead of an array of tables
    (tmp_path / "my.dkb").write_text(
        f"""
[[src_structure]]
name      = "north_breach"
type      = "dike_breach"
src_1     = [{SRC_1[0]}, {SRC_1[1]}]
src_2     = [{SRC_2[0]}, {SRC_2[1]}]
z_crest   = 5.0
z_min     = 1.0
t0        = 3600.0
B0        = 10.0
[src_structure.rule]
operation = "open"
when      = "z1>1"
"""
    )
    with pytest.raises(ValueError, match="must be a list"):
        comp.read(tmp_path / "my.dkb")
