"""Tests for the SfincsDrainageStructures component's TOML (``sfincs.toml.drn``) path.

Covers the ``obs_1``/``obs_2`` and gate ``flow_coef`` fields, the choice of
the file format in ``write()``, the legacy file and input of the former
version, and the create methods per structure type.
"""

import tomllib

import tomli_w
import pytest

# Two line locations already known to fall inside the sfincs_test model
# region (they are the src/dst points of the pump and culvert_simple
# entries in tests/data/sfincs_test/sfincs.drn).
SRC_1 = (322021.9, 5045547.7)
SRC_2 = (322378.7, 5045133.8)
SRC_1_B = (319160.2, 5045262.2)
SRC_2_B = (319167.4, 5044976.8)


def _gate_entry(
    name="GATE01",
    src_1=SRC_1,
    src_2=SRC_2,
    obs_1=None,
    obs_2=None,
    flow_coef=0.9,
    width=12.5,
    sill_elevation=-1.2,
    mannings_n=0.03,
    opening_duration=300.0,
    closing_duration=450.0,
    rules=(
        {"operation": "open", "when": "z1>0.5 & z1<2.0"},
        {"operation": "close", "when": "z1-z2<0.03048"},
    ),
):
    """Build a single ``[[src_structure]]`` gate entry dict.

    ``obs_1``/``obs_2``/``flow_coef`` are only added to the entry when not
    None, so a test can omit them to exercise the "file omits the key"
    path.
    """
    entry = {
        "type": "gate",
        "name": name,
        "src_1": list(src_1),
        "src_2": list(src_2),
        "width": width,
        "sill_elevation": sill_elevation,
        "mannings_n": mannings_n,
        "opening_duration": opening_duration,
        "closing_duration": closing_duration,
    }
    if flow_coef is not None:
        entry["flow_coef"] = flow_coef
    if obs_1 is not None:
        entry["obs_1"] = list(obs_1)
    if obs_2 is not None:
        entry["obs_2"] = list(obs_2)
    if rules:
        entry["rule"] = [dict(r) for r in rules]
    return entry


def _write_toml(path, entries):
    with open(path, "wb") as f:
        tomli_w.dump({"src_structure": list(entries)}, f)


def test_drainage_structures_gate_full_roundtrip(model_config, tmp_path):
    """A gate carrying the full TOML parameter set survives read -> write -> read.

    Covers src/obs/width/sill_elevation/flow_coef/mannings_n/durations and
    rule order (>= 2 rules).
    """
    obs_1 = SRC_1
    obs_2 = (SRC_2[0] + 1000.0, SRC_2[1])
    rules = (
        {"operation": "open", "when": "z1>0.5 & z1<2.0"},
        {"operation": "close", "when": "z1-z2<0.03048"},
        {"operation": "hold", "when": "z1<-999"},
    )
    entry = _gate_entry(src_1=SRC_1, src_2=SRC_2, obs_1=obs_1, obs_2=obs_2, rules=rules)

    toml_path = tmp_path / "sfincs.toml.drn"
    _write_toml(toml_path, [entry])

    model_config.root.set(tmp_path, mode="r+")
    model_config.drainage_structures.read(toml_path)
    gdf0 = model_config.drainage_structures.data

    out_path = tmp_path / "roundtrip.toml.drn"
    model_config.drainage_structures.write(out_path)

    model_config.drainage_structures.clear()
    model_config.drainage_structures.read(out_path)
    gdf1 = model_config.drainage_structures.data

    for gdf in (gdf0, gdf1):
        assert len(gdf) == 1
        row = gdf.iloc[0]
        assert int(row["type"]) == 4
        assert row["width"] == pytest.approx(12.5)
        assert row["sill_elevation"] == pytest.approx(-1.2)
        assert row["flow_coef"] == pytest.approx(0.9)
        assert row["mannings_n"] == pytest.approx(0.03)
        assert row["opening_duration"] == pytest.approx(300.0)
        assert row["closing_duration"] == pytest.approx(450.0)
        assert row["obs_1_x"] == pytest.approx(obs_1[0])
        assert row["obs_1_y"] == pytest.approx(obs_1[1])
        assert row["obs_2_x"] == pytest.approx(obs_2[0])
        assert row["obs_2_y"] == pytest.approx(obs_2[1])
        assert row["rules"] == [dict(r) for r in rules]

        coords = list(row.geometry.coords)
        assert coords[0] == pytest.approx(SRC_1)
        assert coords[-1] == pytest.approx(SRC_2)


def test_drainage_structures_obs_defaults_to_src(model_config, tmp_path):
    """A gate with no ``obs_1``/``obs_2`` in the file gets the src points as obs."""
    entry = _gate_entry(src_1=SRC_1_B, src_2=SRC_2_B, obs_1=None, obs_2=None)

    toml_path = tmp_path / "sfincs.toml.drn"
    _write_toml(toml_path, [entry])

    model_config.root.set(tmp_path, mode="r+")
    model_config.drainage_structures.read(toml_path)
    row = model_config.drainage_structures.data.iloc[0]

    assert row["obs_1_x"] == pytest.approx(SRC_1_B[0])
    assert row["obs_1_y"] == pytest.approx(SRC_1_B[1])
    assert row["obs_2_x"] == pytest.approx(SRC_2_B[0])
    assert row["obs_2_y"] == pytest.approx(SRC_2_B[1])


def test_drainage_structures_obs_equal_to_src_omitted_on_write(model_config, tmp_path):
    """obs == src round-trips through omission: no obs_1/obs_2 keys are written.

    SFINCS itself defaults obs to src when the keys are absent, so writing
    them when they equal src would add keys the source file never had. A
    gate whose obs is explicitly set equal to src (as well as one that
    never specified obs at all) must therefore write no obs_1/obs_2 keys,
    and reading that file back must still yield obs columns equal to src.
    """
    entry = _gate_entry(src_1=SRC_1_B, src_2=SRC_2_B, obs_1=SRC_1_B, obs_2=SRC_2_B)
    toml_path = tmp_path / "sfincs.toml.drn"
    _write_toml(toml_path, [entry])

    model_config.root.set(tmp_path, mode="r+")
    model_config.drainage_structures.read(toml_path)

    out_path = tmp_path / "roundtrip.toml.drn"
    model_config.drainage_structures.write(out_path)

    with open(out_path, "rb") as f:
        doc = tomllib.load(f)
    written = doc["src_structure"][0]
    assert "obs_1" not in written
    assert "obs_2" not in written

    model_config.drainage_structures.clear()
    model_config.drainage_structures.read(out_path)
    row = model_config.drainage_structures.data.iloc[0]

    assert row["obs_1_x"] == pytest.approx(SRC_1_B[0])
    assert row["obs_1_y"] == pytest.approx(SRC_1_B[1])
    assert row["obs_2_x"] == pytest.approx(SRC_2_B[0])
    assert row["obs_2_y"] == pytest.approx(SRC_2_B[1])


def test_drainage_structures_obs_independent_of_src(model_config, tmp_path):
    """``obs_2`` 1000 m from ``src_2`` keeps that distance across a round trip.

    This is the case that failed before the fix: obs columns did not exist
    at all, so any explicit obs_1/obs_2 in the file was silently discarded
    on read.
    """
    obs_1 = SRC_1  # exactly on src_1, as in the reference model
    obs_2 = (SRC_2[0] + 1000.0, SRC_2[1])  # 1000 m east of src_2

    entry = _gate_entry(src_1=SRC_1, src_2=SRC_2, obs_1=obs_1, obs_2=obs_2)
    toml_path = tmp_path / "sfincs.toml.drn"
    _write_toml(toml_path, [entry])

    model_config.root.set(tmp_path, mode="r+")
    model_config.drainage_structures.read(toml_path)

    out_path = tmp_path / "roundtrip.toml.drn"
    model_config.drainage_structures.write(out_path)
    model_config.drainage_structures.clear()
    model_config.drainage_structures.read(out_path)

    row = model_config.drainage_structures.data.iloc[0]
    src_2_after = list(row.geometry.coords)[-1]
    dist = (
        (row["obs_2_x"] - src_2_after[0]) ** 2 + (row["obs_2_y"] - src_2_after[1]) ** 2
    ) ** 0.5

    assert dist == pytest.approx(1000.0, abs=0.01)
    assert row["obs_1_x"] == pytest.approx(obs_1[0])
    assert row["obs_1_y"] == pytest.approx(obs_1[1])


def test_drainage_structures_gate_flow_coef(model_config, tmp_path):
    """A gate's ``flow_coef`` survives a round trip at a non-default value.

    The gate default (also what a file omitting the key falls back to) is
    1.0 -- distinct from the culvert default of 0.6 -- so this file sets
    0.9 to make sure a regression back to either default would be caught.
    """
    entry = _gate_entry(src_1=SRC_1_B, src_2=SRC_2_B, flow_coef=0.9)
    toml_path = tmp_path / "sfincs.toml.drn"
    _write_toml(toml_path, [entry])

    model_config.root.set(tmp_path, mode="r+")
    model_config.drainage_structures.read(toml_path)
    row = model_config.drainage_structures.data.iloc[0]
    assert row["flow_coef"] == pytest.approx(0.9)

    out_path = tmp_path / "roundtrip.toml.drn"
    model_config.drainage_structures.write(out_path)
    model_config.drainage_structures.clear()
    model_config.drainage_structures.read(out_path)
    row2 = model_config.drainage_structures.data.iloc[0]
    assert row2["flow_coef"] == pytest.approx(0.9)


def test_drainage_structures_gate_flow_coef_defaults_to_one(model_config, tmp_path):
    """A gate with no ``flow_coef`` in the file gets the gate default, 1.0.

    Confirmed with the branch author: a gate's flow_coef should default to
    1.0, not the culvert value of 0.6 that hydromt used to stamp on every
    type via ``_DEFAULTS``.
    """
    entry_no_fc = _gate_entry(src_1=SRC_1_B, src_2=SRC_2_B, flow_coef=None)
    toml_path = tmp_path / "sfincs_no_flow_coef.toml.drn"
    _write_toml(toml_path, [entry_no_fc])

    model_config.root.set(tmp_path, mode="r+")
    model_config.drainage_structures.read(toml_path)
    row = model_config.drainage_structures.data.iloc[0]
    assert row["flow_coef"] == pytest.approx(1.0)


def test_drainage_structures_culvert_defaults_are_those_of_sfincs(
    model_config, tmp_path
):
    """Keys that are not in the file get the SFINCS default of the type."""
    entries = [
        {
            "type": "culvert",
            "name": "CULV01",
            "src_1": list(SRC_1_B),
            "src_2": list(SRC_2_B),
            "width": 1.2,
            "height": 1.0,
            "invert_1": 0.2,
            "invert_2": 0.1,
        },
        {
            "type": "gate",
            "name": "GATE01",
            "src_1": list(SRC_1),
            "src_2": list(SRC_2),
            "width": 5.0,
            "sill_elevation": -1.0,
        },
    ]
    toml_path = tmp_path / "sfincs.toml.drn"
    _write_toml(toml_path, entries)

    model_config.root.set(tmp_path, mode="r+")
    model_config.drainage_structures.read(toml_path)
    culvert, gate = (row for _, row in model_config.drainage_structures.data.iterrows())
    assert int(culvert["type"]) == 5
    assert culvert["flow_coef"] == pytest.approx(0.6)
    assert culvert["mannings_n"] == pytest.approx(0.013)
    assert culvert["length"] == 0.0 and culvert["shape"] == "rectangular"
    assert culvert["opening_duration"] == 0.0
    assert gate["flow_coef"] == pytest.approx(1.0)
    assert gate["mannings_n"] == pytest.approx(0.024)
    assert gate["opening_duration"] == 600.0 and gate["closing_duration"] == 600.0


def test_drainage_structures_circular_culvert_and_pump_rules_roundtrip(
    model_config, tmp_path
):
    """A circular culvert keeps its shape, diameter, length and roughness, and
    a pump keeps its rules, on read -> write -> read."""
    rules = [
        {"operation": "open", "when": "z1>0.5"},
        {"operation": "close", "when": "z1<0.2"},
    ]
    entries = [
        {
            "type": "culvert",
            "name": "road_pipe",
            "shape": "circular",
            "src_1": list(SRC_1_B),
            "src_2": list(SRC_2_B),
            "diameter": 0.8,
            "invert_1": 0.10,
            "invert_2": 0.05,
            "length": 15.0,
            "mannings_n": 0.015,
        },
        {
            "type": "pump",
            "name": "south_pump",
            "src_1": list(SRC_1),
            "src_2": list(SRC_2),
            "q": 2.5,
            "rule": rules,
        },
    ]
    toml_path = tmp_path / "sfincs.toml.drn"
    _write_toml(toml_path, entries)

    comp = model_config.drainage_structures
    model_config.root.set(tmp_path, mode="r+")
    comp.read(toml_path)
    out_path = tmp_path / "roundtrip.toml.drn"
    comp.write(out_path)

    with open(out_path, "rb") as f:
        culvert, pump = tomllib.load(f)["src_structure"]
    assert culvert["shape"] == "circular" and culvert["diameter"] == 0.8
    assert culvert["length"] == 15.0 and culvert["mannings_n"] == 0.015
    assert "width" not in culvert and "height" not in culvert
    assert pump["q"] == 2.5 and pump["rule"] == rules
    assert "opening_duration" not in pump

    comp.clear()
    comp.read(out_path)
    assert comp.data.at[0, "shape"] == "circular"
    assert comp.data.at[0, "diameter"] == 0.8
    assert comp.data.at[1, "rules"] == rules


def test_read_legacy_gates(model_config, tmp_path):
    """The gates of the legacy file, as SFINCS converts them: type 4 is open in a
    water level window, type 5 is closed in a time window. Both get an open
    and a close rule; a type 5 is not a detailed culvert."""
    x1, y1, x2, y2 = *SRC_1, *SRC_2
    legacy = tmp_path / "sfincs.drn"
    legacy.write_text(
        f"{x1} {y1} {x2} {y2} 4 12.0 -1.0 0.03 0.5 2.0 300.0\n"
        f"{x1} {y1} {x2} {y2} 5 8.0 -2.0 0.02 3600.0 7200.0 120.0\n"
    )
    comp = model_config.drainage_structures
    model_config.root.set(tmp_path, mode="r+")
    comp.read(legacy)

    level, timed = (row for _, row in comp.data.iterrows())
    assert int(level["type"]) == 4 and int(timed["type"]) == 4
    assert level["width"] == 12.0 and level["sill_elevation"] == -1.0
    assert level["opening_duration"] == 300.0 and level["closing_duration"] == 300.0
    assert level["rules"] == [
        {"operation": "open", "when": "z1>0.5 & z1<2.0"},
        {"operation": "close", "when": "z1<0.5 | z1>2.0"},
    ]
    assert timed["width"] == 8.0 and timed["mannings_n"] == 0.02
    assert timed["rules"] == [
        {"operation": "open", "when": "t<3600.0 | t>=7200.0"},
        {"operation": "close", "when": "t>=3600.0 & t<7200.0"},
    ]

    # gates need the TOML file: the model switches to it, under a new name
    comp.write()
    assert model_config.config.get("drnfile") == "sfincs.toml.drn"
    with open(tmp_path / "sfincs.toml.drn", "rb") as f:
        doc = tomllib.load(f)
    assert [s["type"] for s in doc["src_structure"]] == ["gate", "gate"]


# ---------------------------------------------------------------------------
# File format choice in write(), and input in the form of the former version
# ---------------------------------------------------------------------------


def _lines(*pairs, **columns):
    """GeoDataFrame of two-point lines in the model CRS of sfincs_test."""
    import geopandas as gpd
    from shapely.geometry import LineString

    geoms = [LineString([a, b]) for a, b in pairs]
    return gpd.GeoDataFrame(columns, geometry=geoms, crs=32633)


def test_write_legacy_file_when_it_loses_nothing(model_config, tmp_path):
    """Pumps and simple culverts without names or rules: only the fixed-column file
    is written and drnfile stays on it, so every SFINCS version can read the model."""
    comp = model_config.drainage_structures
    comp.read()  # the pump and culvert of the test model
    assert comp.needs_toml() is False

    model_config.root.set(tmp_path, mode="w+")
    comp.write()
    assert (tmp_path / "sfincs.drn").exists()
    assert not (tmp_path / "sfincs.toml.drn").exists()
    assert model_config.config.get("drnfile") == "sfincs.drn"
    lines = (tmp_path / "sfincs.drn").read_text().split("\n")
    assert lines[0].split()[4:6] == ["1", "10.000"]
    assert lines[1].split()[4:6] == ["2", "40.495"]


def test_write_toml_file_when_needed(model_config, tmp_path):
    """A gate needs the TOML file: a model with a legacy file switches to it and
    drnfile then points at it. Only that file is written, and the model stays on
    TOML afterwards."""
    comp = model_config.drainage_structures
    comp.read()
    model_config.root.set(tmp_path, mode="w+")
    comp.create(
        _lines((SRC_1, SRC_2)),
        stype="gate",
        width=5.0,
        rules=[{"operation": "close", "when": "z1>1.5"}],
        merge=True,
    )
    assert comp.needs_toml() is True
    comp.write()
    assert model_config.config.get("drnfile") == "sfincs.toml.drn"
    with open(tmp_path / "sfincs.toml.drn", "rb") as f:
        doc = tomllib.load(f)
    assert [s["type"] for s in doc["src_structure"]] == [
        "pump",
        "culvert_simple",
        "gate",
    ]
    assert doc["src_structure"][2]["width"] == 5.0
    assert doc["src_structure"][2]["rule"] == [{"operation": "close", "when": "z1>1.5"}]
    assert not (tmp_path / "sfincs.drn").exists()  # no incomplete legacy file

    # without the gate the legacy file could hold the structures again, but a
    # model that is on TOML stays on TOML
    comp.delete(2)
    assert comp.needs_toml() is False
    comp.write()
    assert model_config.config.get("drnfile") == "sfincs.toml.drn"
    assert not (tmp_path / "sfincs.drn").exists()


def test_new_model_writes_toml(model_config, tmp_path):
    """Structures of a new model (not read from a legacy file) go to the TOML
    file, also when the legacy file could hold them."""
    model_config.config.set("drnfile", None)
    comp = model_config.drainage_structures
    comp._initialize(skip_read=True)
    comp.create_pump(_lines((SRC_1, SRC_2)), discharge=2.5)
    assert comp.needs_toml() is False
    assert model_config.config.get("drnfile") == "sfincs.toml.drn"

    model_config.root.set(tmp_path, mode="w+")
    comp.write()
    with open(tmp_path / "sfincs.toml.drn", "rb") as f:
        (pump,) = tomllib.load(f)["src_structure"]
    assert pump["type"] == "pump" and pump["q"] == 2.5 and pump["name"] == "drn_001"


@pytest.mark.parametrize(
    "change",
    ["name", "negative", "rules", "obs", "detailed_culvert"],
)
def test_needs_toml(model_config, change):
    comp = model_config.drainage_structures
    comp.read()
    assert comp.needs_toml() is False
    data = comp.data
    if change == "name":
        data.at[0, "name"] = "pump_1"
    elif change == "negative":
        data.at[1, "direction"] = "negative"
    elif change == "rules":
        data.at[1, "rules"] = [{"operation": "close", "when": "z1>1.0"}]
    elif change == "obs":
        data.at[0, "obs_1_x"] = data.at[0, "obs_1_x"] + 50.0
    elif change == "detailed_culvert":
        data.at[1, "type"] = 5
    assert comp.needs_toml() is True

    # a one-way simple culvert is the legacy check valve: no TOML needed
    comp.read()
    comp.data.at[1, "direction"] = "positive"
    assert comp.needs_toml() is False


def test_create_accepts_deprecated_argument_names(model_config):
    comp = model_config.drainage_structures
    with pytest.warns(DeprecationWarning, match="alpha"):
        comp.create(
            _lines((SRC_1_B, SRC_2_B)), stype="culvert_simple", alpha=0.35, merge=False
        )
    assert comp.data.at[0, "flow_coef"] == 0.35

    with pytest.warns(DeprecationWarning) as record:
        comp.create(
            _lines((SRC_1, SRC_2)),
            stype="gate",
            manning_n=0.03,
            closing_time=600.0,
            zmin=0.5,
            zmax=2.0,
            merge=False,
        )
    message = str(record[0].message)
    for name in ("manning_n", "closing_time", "zmin", "zmax"):
        assert name in message
    row = comp.data.iloc[0]
    assert row["mannings_n"] == 0.03
    assert row["opening_duration"] == 600.0 and row["closing_duration"] == 600.0
    assert row["rules"] == [
        {"operation": "open", "when": "z1>0.5 & z1<2.0"},
        {"operation": "close", "when": "z1<0.5 | z1>2.0"},
    ]


def test_create_with_columns_of_the_former_version(model_config, recwarn):
    """A "discharge" column gives the pump discharge and the culvert coefficient, a
    type 3 is the check valve, and stype "culvert" keeps its former meaning."""
    comp = model_config.drainage_structures
    comp.create(
        _lines(
            (SRC_1, SRC_2),
            (SRC_1_B, SRC_2_B),
            (SRC_1, SRC_2_B),
            discharge=[10.0, 40.495, 0.5],
            type=[1, 2, 3],
        ),
        merge=False,
    )
    data = comp.data
    assert list(data["type"]) == [1, 2, 2]
    assert data.at[0, "q"] == 10.0
    assert data.at[1, "flow_coef"] == 40.495 and data.at[1, "direction"] == "both"
    assert data.at[2, "flow_coef"] == 0.5 and data.at[2, "direction"] == "positive"
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]
    assert comp.needs_toml() is False

    with pytest.warns(DeprecationWarning, match="par1"):
        comp.create(_lines((SRC_1, SRC_2), par1=[3.0]), stype="pump", merge=False)
    assert comp.data.at[0, "q"] == 3.0

    with pytest.warns(DeprecationWarning, match="culvert_simple"):
        comp.create(
            _lines((SRC_1_B, SRC_2_B), discharge=[0.4]), stype="culvert", merge=False
        )
    assert comp.data.at[0, "type"] == 2 and comp.data.at[0, "flow_coef"] == 0.4

    # without any input of the former form, "culvert" is the detailed culvert
    comp.create(_lines((SRC_1_B, SRC_2_B)), stype="culvert", width=2.0, merge=False)
    assert comp.data.at[0, "type"] == 5 and comp.data.at[0, "width"] == 2.0
    assert comp.needs_toml() is True


def test_create_from_own_data_keeps_all_parameters(model_config):
    """Passing the structures of the component back into create(), as an editor does
    after moving a line, keeps every parameter, the gate rules included."""
    comp = model_config.drainage_structures
    comp.create(_lines((SRC_1, SRC_2)), stype="pump", discharge=2.5, merge=False)
    comp.create(
        _lines((SRC_1_B, SRC_2_B)), stype="culvert_simple", flow_coef=0.35, merge=True
    )
    comp.create(
        _lines((SRC_1_B, SRC_2_B)),
        stype="culvert",
        flow_coef=0.7,
        width=2.0,
        height=1.5,
        invert_1=-1.0,
        invert_2=-1.2,
        submergence_ratio=0.8,
        merge=True,
    )
    rules = [
        {"operation": "open", "when": "z1>0.5"},
        {"operation": "close", "when": "z1<0.1"},
    ]
    comp.create(
        _lines((SRC_1, SRC_2)),
        stype="gate",
        width=12.0,
        sill_elevation=-1.0,
        mannings_n=0.03,
        opening_duration=300.0,
        closing_duration=450.0,
        rules=rules,
        merge=True,
    )
    before = comp.data.copy()
    assert list(before["type"]) == [1, 2, 5, 4]

    comp.create(before, merge=False)

    after = comp.data
    assert list(after["type"]) == [1, 2, 5, 4]
    for col in ("q", "flow_coef", "width", "height", "invert_1", "invert_2"):
        assert list(after[col]) == list(before[col]), col
    for col in ("sill_elevation", "mannings_n", "opening_duration", "direction"):
        assert list(after[col]) == list(before[col]), col
    assert after.at[3, "rules"] == rules
    assert after.at[0, "rules"] == []


def test_set_with_other_index_writes_legacy_file(model_config, tmp_path):
    """The index labels of the input do not matter: the legacy file has one complete
    row per structure."""
    comp = model_config.drainage_structures
    comp.read()
    data = comp.data.copy()
    data.index = [5, 6]
    comp.set(data, merge=False)
    assert list(comp.data.index) == [0, 1]

    model_config.root.set(tmp_path, mode="w+")
    comp.write()
    lines = (tmp_path / "sfincs.drn").read_text().strip().split("\n")
    assert len(lines) == 2
    assert lines[0].split()[4:6] == ["1", "10.000"]
    assert lines[1].split()[4:6] == ["2", "40.495"]


def test_create_gate_flow_coef(model_config):
    comp = model_config.drainage_structures
    comp.create(_lines((SRC_1, SRC_2)), stype="gate", flow_coef=0.9, merge=False)
    assert comp.data.at[0, "flow_coef"] == 0.9
    # without the argument: the SFINCS defaults, 1.0 for a gate and 0.6 for a
    # detailed culvert, and 0.5 for a simple culvert, as it was; a gate takes
    # 600 s to open
    comp.create(_lines((SRC_1, SRC_2)), stype="gate", merge=False)
    assert comp.data.at[0, "flow_coef"] == 1.0
    assert comp.data.at[0, "opening_duration"] == 600.0
    comp.create(_lines((SRC_1_B, SRC_2_B)), stype="culvert_simple", merge=False)
    assert comp.data.at[0, "flow_coef"] == 0.5
    comp.create(_lines((SRC_1_B, SRC_2_B)), stype="culvert", merge=False)
    assert comp.data.at[0, "flow_coef"] == 0.6


def test_create_rules_column_overrides_argument(model_config):
    """Like the other columns, a rules column takes precedence over the argument;
    rows without rules in the column use the argument."""
    own = [{"operation": "open", "when": "z1>0.5"}]
    arg = [{"operation": "close", "when": "z1>2.0"}]
    comp = model_config.drainage_structures
    source = _lines(
        (SRC_1, SRC_2),
        (SRC_1_B, SRC_2_B),
        (SRC_1, SRC_2_B),
        rules=[own, None, []],
    )
    comp.create(source, stype="gate", rules=arg, merge=False)
    assert comp.data.at[0, "rules"] == own
    assert comp.data.at[1, "rules"] == arg
    assert comp.data.at[2, "rules"] == []

    # the structures of the component passed back in keep their own rules
    comp.create(comp.data.copy(), stype="gate", rules=arg, merge=False)
    assert comp.data.at[0, "rules"] == own
    assert comp.data.at[2, "rules"] == []


def test_set_keeps_structures_with_both_ends_in_the_model(model_config):
    """The ends of a structure are cells of the model; the line between them is
    not checked, so that it may cross cells that were cut from the grid."""
    comp = model_config.drainage_structures
    minx, miny, maxx, maxy = model_config.region.total_bounds
    inside_1 = (minx + 0.3 * (maxx - minx), miny + 0.5 * (maxy - miny))
    inside_2 = (minx + 0.6 * (maxx - minx), miny + 0.5 * (maxy - miny))
    outside = (minx - 1000.0, miny - 1000.0)
    gdf = _lines((inside_1, inside_2), (inside_1, outside), (outside, outside))
    gdf["name"] = ["in", "half", "out"]
    comp.set(gdf, merge=False)
    assert list(comp.data["name"]) == ["in"]
    with pytest.raises(ValueError, match="None of drainage structures"):
        comp.set(gdf.iloc[1:], merge=False)


def test_set_rejects_unknown_type(model_config):
    comp = model_config.drainage_structures
    with pytest.raises(ValueError, match="Unsupported drainage structure type"):
        comp.set(_lines((SRC_1, SRC_2), type=[99]), merge=False)
    # ... and an unknown shape or direction in a column
    with pytest.raises(ValueError, match="Unsupported shape"):
        comp.create_culvert(
            _lines((SRC_1, SRC_2), shape=["triangle"]),
            width=1.0,
            height=1.0,
            invert_1=0.0,
            invert_2=0.0,
        )
    with pytest.raises(ValueError, match="Unsupported direction"):
        comp.create(_lines((SRC_1, SRC_2), direction=["up"]), stype="culvert_simple")


def test_create_former_calls(model_config):
    """Calls in the form of the former version: the arguments that moved are
    keyword-only, a check valve stays one way, any deprecated argument keeps
    the former meaning of "culvert", and an empty list of rules is kept."""
    comp = model_config.drainage_structures
    line = (SRC_1, SRC_2)
    # was: locations, stype, discharge, alpha, width, sill_elevation, ...
    with pytest.raises(TypeError):
        comp.create(_lines(line), "gate", 0.0, 1.0, 5.0, -1.0)

    comp.create(_lines(line, type=[3], direction=["both"]), merge=False)
    assert comp.data.at[0, "direction"] == "positive"

    with pytest.warns(DeprecationWarning):
        comp.create(_lines(line), stype="culvert", manning_n=0.02, merge=False)
    assert comp.data.at[0, "type"] == 2

    with pytest.warns(DeprecationWarning):
        comp.create(_lines(line), stype="gate", zmin=0.5, rules=[], merge=False)
    assert comp.data.at[0, "rules"] == []


def test_create_per_type(model_config):
    """The create methods per type: the required settings come from the argument
    or from a column, and are checked before any default is filled in."""
    comp = model_config.drainage_structures
    line, line_b = (SRC_1, SRC_2), (SRC_1_B, SRC_2_B)

    # pump: the argument for all, or a value per pump in a column
    comp.create_pump(_lines(line), discharge=2.5, merge=False)
    comp.create_pump(_lines(line_b, q=[4.0]))
    assert list(comp.data["type"]) == [1, 1]
    assert list(comp.data["q"]) == [2.5, 4.0]
    with pytest.raises(ValueError, match="'discharge'"):
        comp.create_pump(_lines(line))

    # simple culvert; a value in the column goes before the argument
    comp.create_culvert_simple(
        _lines(line, line_b, flow_coef=[0.3, None]),
        flow_coef=0.5,
        direction="positive",
        merge=False,
    )
    assert list(comp.data["flow_coef"]) == [0.3, 0.5]
    assert set(comp.data["direction"]) == {"positive"}
    with pytest.raises(ValueError, match="'flow_coef'"):
        comp.create_culvert_simple(_lines(line))

    # detailed culvert: what is required follows from the shape
    comp.create_culvert(
        _lines(line), width=1.2, height=1.0, invert_1=0.2, invert_2=0.1, merge=False
    )
    row = comp.data.iloc[0]
    assert int(row["type"]) == 5 and row["shape"] == "rectangular"
    assert row["flow_coef"] == 0.6 and row["mannings_n"] == 0.013
    comp.create_culvert(
        _lines(line), shape="circular", diameter=0.8, invert_1=0.2, invert_2=0.1
    )
    assert comp.data.at[1, "shape"] == "circular"
    assert comp.data.at[1, "diameter"] == 0.8
    with pytest.raises(ValueError, match="'height'"):
        comp.create_culvert(_lines(line), width=1.2, invert_1=0.2, invert_2=0.1)
    with pytest.raises(ValueError, match="'invert_1', 'invert_2', 'diameter'"):
        comp.create_culvert(_lines(line), shape="circular", width=1.2, height=1.0)

    # gate
    rules = [{"operation": "close", "when": "z2>1.5"}]
    comp.create_gate(
        _lines(line), width=5.0, sill_elevation=-1.0, rules=rules, merge=False
    )
    row = comp.data.iloc[0]
    assert int(row["type"]) == 4 and row["width"] == 5.0
    assert row["opening_duration"] == 600.0 and row["rules"] == rules
    with pytest.raises(ValueError, match="'sill_elevation'"):
        comp.create_gate(_lines(line), width=5.0)

    # the input cannot make it another type of structure
    with pytest.raises(ValueError, match="other types"):
        comp.create_pump(_lines(line, type=[4]), discharge=1.0)
