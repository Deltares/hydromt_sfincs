import json
import logging
import tomllib
import warnings
from os.path import join
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import tomli_w
from shapely.geometry import LineString, Point

from hydromt import hydromt_step
from hydromt.model.components import ModelComponent

from hydromt_sfincs import readers, writers

if TYPE_CHECKING:
    from hydromt_sfincs.sfincs import SfincsModel

logger = logging.getLogger(f"hydromt.{__name__}")


# Structure types: the integer code in the ``type`` column of the data and the
# name in the TOML file. Code 3 was the check valve of the legacy file, which
# is a simple culvert with direction "positive"; it is not stored.
_TYPE_NAMES: dict = {1: "pump", 2: "culvert_simple", 4: "gate", 5: "culvert"}
_TYPE_CODES: dict = {
    "pump": 1,
    "culvert_simple": 2,
    "check_valve": 2,
    "gate": 4,
    "culvert": 5,
}
_DIRECTIONS = ("both", "positive", "negative")
_SHAPES = ("rectangular", "circular")

# Values for the parameter columns of a structure, stamped on every row by
# :meth:`SfincsDrainageStructures._set_defaults` before the values of a file or
# of ``create()`` are applied, so that every row has a value in every column
# whatever its type. Where SFINCS has a default for a key, this is it (see
# docs/input_structures.rst of SFINCS); some differ per type, see
# _TYPE_DEFAULTS.
_DEFAULTS: dict = {
    "q": 0.0,
    "flow_coef": 1.0,
    "direction": "both",
    "shape": "rectangular",
    "width": 10.0,
    "height": 2.0,
    "diameter": 0.0,
    "length": 0.0,
    "sill_elevation": 0.0,
    "mannings_n": 0.024,
    "invert_1": 0.0,
    "invert_2": 0.0,
    "submergence_ratio": 0.67,
    "opening_duration": 0.0,
    "closing_duration": 0.0,
    "obs_1_x": np.nan,
    "obs_1_y": np.nan,
    "obs_2_x": np.nan,
    "obs_2_y": np.nan,
}

# Defaults that depend on the structure type: a gate opens and closes in
# 600 s (the other types at once), and a detailed culvert has the discharge
# coefficient of an orifice and the roughness of a concrete barrel (the SFINCS
# defaults). SFINCS requires the flow coefficient of a simple culvert, which
# lumps the size of the culvert and has no natural default; 0.5 is the default
# of hydromt_sfincs before the TOML format (the former ``alpha``).
_TYPE_DEFAULTS: dict = {
    2: {"flow_coef": 0.5},
    4: {"opening_duration": 600.0, "closing_duration": 600.0},
    5: {"flow_coef": 0.6, "mannings_n": 0.013},
}

# Valid rule operations (see sfincs_src_structures.f90): each rule is an
# {"operation": ..., "when": ...} dict; rules are evaluated in order and the
# first whose "when" expression fires sets the target (open -> 1.0,
# close -> 0.0, hold -> freeze). If none fires the structure holds.
_RULE_OPERATIONS = ("open", "close", "hold")

# Parameter columns of the former fixed-column schema, still accepted as input
# of create() (see _apply_legacy_columns)
_LEGACY_PAR_COLUMNS = ("par1", "par2", "par3", "par4", "par5", "par6")

_TOML_SUFFIX = ".toml.drn"


class SfincsDrainageStructures(ModelComponent):
    """SFINCS drainage structures component.

    This component handles reading, writing, and creating drainage structures
    such as pumps, culverts, and gates in a SFINCS model.
    """

    def __init__(
        self,
        model: "SfincsModel",
    ):
        self._filename: str = "sfincs.drn"
        self._data: gpd.GeoDataFrame = None
        # Format of the file the structures were read from: "legacy" (the
        # fixed-column file), "toml", or None for a new model.
        self._format: Optional[str] = None
        super().__init__(
            model=model,
        )

    @property
    def data(self) -> gpd.GeoDataFrame:
        """Drainage structures data, returns geopandas.GeoDataFrame"""
        if self._data is None:
            self._initialize()
        return self._data

    @property
    def gdf(self) -> gpd.GeoDataFrame:
        """Drainage structures data, returns geopandas.GeoDataFrame"""
        return self.data

    @property
    def nr_lines(self) -> int:
        """
        Return the number of line locations currently stored.
        """
        if hasattr(self.data, "index"):
            return len(self.data.index)
        return 0

    @property
    def list_names(self):
        """Give list of names of drainage structures."""
        if self.data.empty:
            return []
        ipump = 0
        iculvert_simple = 0
        iculvert = 0
        igate = 0
        names = []
        for index, row in self.data.iterrows():
            t = int(row["type"])
            if t == 1:
                ipump += 1
                names.append(f"Pump {ipump}")
            elif t == 2:
                iculvert_simple += 1
                names.append(f"Culvert {iculvert_simple}")
            elif t == 4:
                igate += 1
                names.append(f"Gate {igate}")
            elif t == 5:
                iculvert += 1
                names.append(f"Culvert {iculvert}")
            else:
                names.append(f"Drainage {index + 1}")
        return names

    def _initialize(self, skip_read: bool = False) -> None:
        """Initialize drainage structures."""
        if self._data is None:
            self._data = gpd.GeoDataFrame()
            if self.root.is_reading_mode() and not skip_read:
                self.read()

    def _set_defaults(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Stamp every parameter column on ``gdf`` with its default.

        Called before the values of a file or of ``create()`` are copied in,
        so every row ends up with a value for every column regardless of
        which structure type it is. ``gdf`` has a default (0..n-1) index.
        """
        for col, default in _DEFAULTS.items():
            gdf[col] = default
        for t, defaults in _TYPE_DEFAULTS.items():
            for col, default in defaults.items():
                gdf.loc[gdf["type"] == t, col] = default
        # Ordered list of control rules per row; each entry is an
        # {"operation": "open"/"close"/"hold", "when": "<expr>"} dict.
        gdf["rules"] = [[] for _ in range(len(gdf))]
        # Observation points are where SFINCS senses z1/z2 for the control
        # rules; they are independent of src_1/src_2, which are where water
        # is actually removed and added. When a file omits them, the source
        # points are the only sensible fallback.
        for i, geom in enumerate(gdf.geometry):
            coords = list(geom.coords)
            gdf.at[i, "obs_1_x"], gdf.at[i, "obs_1_y"] = coords[0]
            gdf.at[i, "obs_2_x"], gdf.at[i, "obs_2_y"] = coords[-1]
        return gdf

    # ----- read ---------------------------------------------------------

    def read(self, filename: str | Path = None):
        """Read SFINCS drainage structures file.

        The format follows from the content of the file: a TOML file with
        ``[[src_structure]]`` entries (SFINCS v2026.02), or else the legacy
        fixed-column ``.drn`` file. The legacy types are translated: the
        check valve (3) becomes a simple culvert with
        ``direction="positive"``, and the gates (4: open in a water level
        window, 5: closed in a time window) become gates with the
        corresponding ``open`` and ``close`` rules.
        """

        self.root._assert_read_mode()

        abs_file_path = self.model.config.get_set_file_variable(
            "drnfile", value=filename
        )

        if abs_file_path is None:
            return
        elif not abs_file_path.exists():
            raise FileNotFoundError(
                f"Drainage structures file not found: {abs_file_path}"
            )

        if _is_toml(abs_file_path):
            self._read_toml(abs_file_path)
            self._format = "toml"
        else:
            self._read_legacy(abs_file_path)
            self._format = "legacy"

    def _read_legacy(self, filename: Path) -> None:
        """Read the legacy fixed-column file into the named columns.

        The conversion is the one SFINCS does itself (``convert_legacy_to_toml``
        in ``sfincs_src_structures.f90``).
        """
        legacy = readers.read_drn(filename, crs=self.model.crs)
        if legacy.empty:
            self._data = gpd.GeoDataFrame()
            return

        legacy = legacy.reset_index(drop=True)
        legacy_types = legacy["type"].astype(int).values
        unknown = sorted({int(t) for t in legacy_types if t not in (1, 2, 3, 4, 5)})
        if unknown:
            raise ValueError(
                f"Unknown drainage structure type(s) {unknown} in {filename}; "
                "the legacy file has types 1 (pump), 2 (culvert), 3 (check "
                "valve), 4 and 5 (gates)."
            )

        # legacy type -> type in the data
        to_type = {1: 1, 2: 2, 3: 2, 4: 4, 5: 4}
        gdf = gpd.GeoDataFrame(
            {
                "name": ["" for _ in range(len(legacy))],
                "type": [to_type[int(t)] for t in legacy_types],
            },
            geometry=legacy.geometry.values,
            crs=self.model.crs,
        )
        self._set_defaults(gdf)

        for idx in range(len(legacy)):
            row = legacy.iloc[idx]
            t = int(legacy_types[idx])
            if t == 1:
                gdf.at[idx, "q"] = float(row["par1"])
            elif t in (2, 3):
                gdf.at[idx, "flow_coef"] = float(row["par1"])
                gdf.at[idx, "direction"] = "positive" if t == 3 else "both"
            else:
                # gates: width, sill elevation, Manning's n, the window (water
                # levels for type 4, times for type 5) and the closing time
                gdf.at[idx, "width"] = float(row["par1"])
                gdf.at[idx, "sill_elevation"] = float(row["par2"])
                gdf.at[idx, "mannings_n"] = float(row["par3"])
                gdf.at[idx, "rules"] = _legacy_gate_rules(
                    float(row["par4"]), float(row["par5"]), timed=(t == 5)
                )
                gdf.at[idx, "closing_duration"] = float(row["par6"])
                gdf.at[idx, "opening_duration"] = float(row["par6"])

        self.set(gdf, merge=False)

    def _read_toml(self, filename: Path) -> None:
        """Read the TOML file (``[[src_structure]]`` entries).

        See ``docs/input_structures.rst`` of SFINCS for the keys. Keys that
        are not in the file get the SFINCS default. The ``check_valve`` type
        is read as ``culvert_simple`` with ``direction="positive"``.

        Control rules are read from the ordered ``[[src_structure.rule]]``
        tables (``operation`` = ``"open"``/``"close"``/``"hold"`` + ``when``)
        into the ``rules`` column, for every structure type. Files with the
        scalar ``rules_open`` / ``rules_close`` keys of an early version are
        still accepted.
        """
        with open(filename, "rb") as f:
            doc = tomllib.load(f)
        structs = doc.get("src_structure", []) or []

        names: list[str] = []
        types: list[int] = []
        geoms: list = []
        entries: list[dict] = []
        for entry in structs:
            ztype = str(entry.get("type", "")).lower()
            if ztype not in _TYPE_CODES:
                logger.warning(
                    "Skipping src_structure %r: unsupported type %r",
                    entry.get("name"),
                    ztype,
                )
                continue

            src_1 = entry.get("src_1", [0.0, 0.0])
            src_2 = entry.get("src_2", [0.0, 0.0])
            x1, y1 = float(src_1[0]), float(src_1[1])
            x2, y2 = float(src_2[0]), float(src_2[1])

            names.append(str(entry.get("name", "") or ""))
            types.append(_TYPE_CODES[ztype])
            geoms.append(LineString([(x1, y1), (x2, y2)]))
            entries.append({"_toml_type": ztype, **entry})

        if not entries:
            self._data = gpd.GeoDataFrame()
            return

        gdf = gpd.GeoDataFrame(
            {"name": names, "type": types},
            geometry=geoms,
            crs=self.model.crs,
        )
        self._set_defaults(gdf)

        def copy_floats(idx: int, entry: dict, keys: tuple) -> None:
            for key in keys:
                if key in entry:
                    gdf.at[idx, key] = float(entry[key])

        for idx, entry in enumerate(entries):
            t = int(gdf.at[idx, "type"])

            # Keys of every type. The observation points default (stamped
            # by _set_defaults) to the structure's own src points.
            for key in ("obs_1", "obs_2"):
                obs = entry.get(key)
                if obs is not None:
                    gdf.at[idx, f"{key}_x"] = float(obs[0])
                    gdf.at[idx, f"{key}_y"] = float(obs[1])
            copy_floats(idx, entry, ("opening_duration", "closing_duration"))

            if t == 1:
                copy_floats(idx, entry, ("q",))
            elif t == 2:
                copy_floats(idx, entry, ("flow_coef",))
            elif t == 4:
                copy_floats(
                    idx, entry, ("width", "sill_elevation", "mannings_n", "flow_coef")
                )
            elif t == 5:
                shape = str(entry.get("shape", "") or "rectangular").lower()
                if shape not in _SHAPES:
                    raise ValueError(
                        f"src_structure {entry.get('name')!r}: unknown shape "
                        f"{shape!r}; expected one of {_SHAPES}"
                    )
                gdf.at[idx, "shape"] = shape
                copy_floats(
                    idx,
                    entry,
                    (
                        "width",
                        "height",
                        "diameter",
                        "invert_1",
                        "invert_2",
                        "flow_coef",
                        "length",
                        "mannings_n",
                        "submergence_ratio",
                    ),
                )

            if t in (2, 5):
                direction = str(entry.get("direction", "") or "both").lower()
                if entry["_toml_type"] == "check_valve":
                    direction = "positive"
                gdf.at[idx, "direction"] = (
                    direction if direction in _DIRECTIONS else "both"
                )

            # Rules, for every type. Order matters: SFINCS evaluates the
            # rules in order and the first whose "when" fires wins.
            rules: list[dict] = []
            for j, r in enumerate(entry.get("rule", []) or []):
                op = str(r.get("operation", "")).lower().strip()
                when = str(r.get("when", "") or "").strip()
                if op not in _RULE_OPERATIONS or not when:
                    logger.warning(
                        "Skipping invalid rule %d of src_structure %r "
                        "(operation=%r, when=%r)",
                        j + 1,
                        entry.get("name", idx),
                        op,
                        when,
                    )
                    continue
                rules.append({"operation": op, "when": when})
            # Scalar keys of an early version, when there are no rule tables
            if not rules:
                rule_open = str(entry.get("rules_open", "") or "").strip()
                rule_close = str(entry.get("rules_close", "") or "").strip()
                if rule_open:
                    rules.append({"operation": "open", "when": rule_open})
                if rule_close:
                    rules.append({"operation": "close", "when": rule_close})
            gdf.at[idx, "rules"] = rules

        self.set(gdf, merge=False)

    # ----- write --------------------------------------------------------

    def write(self, filename: str | Path = None):
        """Write SFINCS drainage structures.

        One file is written, in the format of the model:

        * Structures that were read from a legacy fixed-column file are
          written to that format again, as long as it can hold them without
          loss (only pumps and simple culverts, without names, rules or
          separate observation points, see :meth:`needs_toml`). This file is
          read by all SFINCS versions.
        * Otherwise the TOML file is written: for a new model, for
          structures that were read from a TOML file, and when the legacy
          format cannot hold the structures. This needs SFINCS v2026.02 or
          later.

        When a model switches from the legacy file to TOML, the file gets a
        new name (``sfincs.drn`` becomes ``sfincs.toml.drn``), ``drnfile`` is
        pointed at it and a warning is logged. The legacy file is left as it
        is.

        Parameters
        ----------
        filename : str or Path, optional
            File name; by default ``drnfile`` from the model config, or
            ``sfincs.toml.drn`` for a new model.
        """

        self.root._assert_write_mode()

        if self.data.empty:
            logger.debug("No drainage structures data available to write.")
            return

        legacy = self._format == "legacy" and not self.needs_toml()
        abs_file_path = self.model.config.get_set_file_variable(
            key="drnfile",
            value=filename,
            default=self._filename if legacy else _toml_name(self._filename),
        )

        if (
            self._format == "legacy"
            and not legacy
            and not abs_file_path.name.endswith(_TOML_SUFFIX)
        ):
            # The model had a legacy file, which cannot hold these structures
            toml_path = abs_file_path.with_name(_toml_name(abs_file_path.name))
            logger.warning(
                "The drainage structures need the TOML file format of SFINCS "
                "v2026.02: writing %s instead of the legacy file %s, and "
                "pointing drnfile at it.",
                toml_path.name,
                abs_file_path.name,
            )
            abs_file_path = self.model.config.get_set_file_variable(
                key="drnfile", value=toml_path
            )

        abs_file_path.parent.mkdir(parents=True, exist_ok=True)
        if legacy:
            self._write_legacy(abs_file_path)
        else:
            self._write_toml(abs_file_path)
            self._format = "toml"

        if self.model.write_gis:
            # GeoJSON fields cannot hold lists — serialize the rules
            # column to a JSON string for the gis sidecar only.
            gis_gdf = self.data.copy()
            if "rules" in gis_gdf.columns:
                gis_gdf["rules"] = gis_gdf["rules"].apply(
                    lambda r: json.dumps(r) if isinstance(r, list) else ""
                )
            writers.write_vector(
                gis_gdf,
                name="drn",
                root=join(self.model.root.path, "gis"),
            )

    def needs_toml(self) -> bool:
        """Whether the structures need the TOML file format.

        The legacy fixed-column format holds a pump (discharge) and a simple
        culvert (flow coefficient; two-way, or one-way as the legacy check
        valve). Anything else needs TOML (SFINCS v2026.02 or later): gates,
        detailed culverts, a ``"negative"`` flow direction, control rules,
        opening or closing durations, observation points that differ from
        the source points, and names.
        """
        data = self.data
        if data.empty:
            return False
        for _, row in data.iterrows():
            t = int(row["type"])
            if t not in (1, 2):
                return True
            if str(row.get("name", "") or "").strip():
                return True
            rules = row.get("rules")
            if isinstance(rules, list) and len(rules) > 0:
                return True
            for key in ("opening_duration", "closing_duration"):
                value = row.get(key)
                if pd.notna(value) and float(value) != 0.0:
                    return True
            if t == 2:
                direction = str(row.get("direction", "") or "both").lower()
                if direction not in ("both", "positive"):
                    return True
            coords = list(row.geometry.coords)
            for (x, y), key in ((coords[0], "obs_1"), (coords[-1], "obs_2")):
                ox, oy = row.get(f"{key}_x"), row.get(f"{key}_y")
                if (
                    pd.notna(ox)
                    and pd.notna(oy)
                    and (float(ox), float(oy))
                    != (
                        float(x),
                        float(y),
                    )
                ):
                    return True
        return False

    def _write_legacy(self, filename: Path) -> None:
        """Write the legacy fixed-column file.

        Only called when it can hold the structures (see :meth:`needs_toml`):
        pumps (type 1, discharge) and simple culverts (type 2, or 3 for a
        one-way culvert: the check valve; flow coefficient).
        """
        data = self.data
        n = len(data)
        legacy = gpd.GeoDataFrame(
            {
                "type": [0] * n,
                "par1": [0.0] * n,
                "par2": [0.0] * n,
                "par3": [0.0] * n,
                "par4": [0.0] * n,
                "par5": [0.0] * n,
                "par6": [0.0] * n,
            },
            geometry=data.geometry.values,
            crs=self.model.crs,
        )
        for idx, (_, row) in enumerate(data.iterrows()):
            if int(row["type"]) == 1:
                legacy.at[idx, "type"] = 1
                legacy.at[idx, "par1"] = float(row["q"])
            else:
                direction = str(row.get("direction", "") or "both").lower()
                legacy.at[idx, "type"] = 3 if direction == "positive" else 2
                legacy.at[idx, "par1"] = float(row["flow_coef"])

        fmt = "%11.6f" if self.model.crs.is_geographic else "%11.1f"
        writers.write_drn(filename, legacy, fmt=fmt)

    def _write_toml(self, filename: Path) -> None:
        """Write the TOML file: one ``[[src_structure]]`` entry per structure.

        Every entry has the keys of its type. The rules of a structure are
        written in order as an array of ``rule`` tables (``operation`` and
        ``when``), which is the same TOML data as ``[[src_structure.rule]]``.
        A structure needs a name in this format: one without gets
        ``drn_001``, ...
        """
        data = self.data
        used = {str(n).strip() for n in data.get("name", []) if str(n or "").strip()}

        tables: list[dict] = []
        for idx, (_, row) in enumerate(data.iterrows()):
            coords = list(row.geometry.coords)
            x1, y1 = float(coords[0][0]), float(coords[0][1])
            x2, y2 = float(coords[-1][0]), float(coords[-1][1])

            t = int(row["type"])
            name = str(row.get("name", "") or "").strip()
            if not name:
                i = idx + 1
                while f"drn_{i:03d}" in used:
                    i += 1
                name = f"drn_{i:03d}"
                used.add(name)

            entry: dict = {
                "type": _TYPE_NAMES[t],
                "name": name,
                "src_1": [x1, y1],
                "src_2": [x2, y2],
            }
            # SFINCS defaults obs to src when the keys are absent, so only
            # emit them when they differ from src -- writing them when
            # equal would add keys the source file never had.
            obs_1_x, obs_1_y = float(row["obs_1_x"]), float(row["obs_1_y"])
            obs_2_x, obs_2_y = float(row["obs_2_x"]), float(row["obs_2_y"])
            if (obs_1_x, obs_1_y) != (x1, y1):
                entry["obs_1"] = [obs_1_x, obs_1_y]
            if (obs_2_x, obs_2_y) != (x2, y2):
                entry["obs_2"] = [obs_2_x, obs_2_y]

            if t in (2, 5):
                direction = str(row.get("direction", "") or "both").lower()
                entry["direction"] = direction if direction in _DIRECTIONS else "both"

            if t == 1:
                entry["q"] = float(row["q"])
            elif t == 2:
                entry["flow_coef"] = float(row["flow_coef"])
            elif t == 4:
                entry["width"] = float(row["width"])
                entry["sill_elevation"] = float(row["sill_elevation"])
                entry["mannings_n"] = float(row["mannings_n"])
                entry["flow_coef"] = float(row["flow_coef"])
            elif t == 5:
                shape = str(row.get("shape", "") or "rectangular").lower()
                if shape == "circular":
                    entry["shape"] = shape
                    entry["diameter"] = float(row["diameter"])
                else:
                    entry["width"] = float(row["width"])
                    entry["height"] = float(row["height"])
                entry["invert_1"] = float(row["invert_1"])
                entry["invert_2"] = float(row["invert_2"])
                entry["flow_coef"] = float(row["flow_coef"])
                entry["length"] = float(row["length"])
                entry["mannings_n"] = float(row["mannings_n"])
                entry["submergence_ratio"] = float(row["submergence_ratio"])

            # A gate always gets its durations; the other types open and
            # close at once unless a duration is set.
            for key in ("opening_duration", "closing_duration"):
                value = float(row[key])
                if t == 4 or value != 0.0:
                    entry[key] = value

            # Rules, for every type, in order: the first rule whose "when"
            # fires wins.
            stored = row.get("rules")
            rules: list[dict] = []
            if isinstance(stored, list):
                for j, r in enumerate(stored):
                    op = str(r.get("operation", "")).lower().strip()
                    when = str(r.get("when", "") or "").strip()
                    if op not in _RULE_OPERATIONS or not when:
                        logger.warning(
                            "Skipping invalid rule %d of drainage structure %r "
                            "(operation=%r, when=%r)",
                            j + 1,
                            name,
                            op,
                            when,
                        )
                        continue
                    rules.append({"operation": op, "when": when})
            if rules:
                entry["rule"] = rules

            tables.append(entry)

        with open(filename, "wb") as f:
            tomli_w.dump({"src_structure": tables}, f)

    # ----- set / create / delete / clear --------------------------------

    def set(self, gdf: gpd.GeoDataFrame, merge: bool = True):
        """Set SFINCS drainage structures.

        Parameters
        ----------
        gdf: geopandas.GeoDataFrame
            Set GeoDataFrame with drainage structures to self.data.
            Note that the gdf should have the same CRS as the model.
        merge: bool
            Merge with existing drainage structures. If False, overwrite existing drainage structures.

        .. note::
            When directly using the set method, the GeoDataFrame needs to be in the same CRS as SFINCS model.
        """

        if not gdf.geometry.type.isin(["LineString"]).all():
            raise ValueError("Drainage structures must be of type LineString.")
        if not gdf.crs == self.model.crs:
            raise ValueError(
                f"Drainage structures CRS {gdf.crs} does not match model CRS {self.model.crs}."
            )
        if "type" in gdf.columns:
            valid = gdf["type"].isin(list(_TYPE_NAMES))
            if not valid.all():
                raise ValueError(
                    "Unsupported drainage structure type(s) "
                    f"{sorted(set(gdf.loc[~valid, 'type'].tolist()), key=str)}; "
                    "expected 1 (pump), 2 (simple culvert), 4 (gate) or 5 "
                    "(detailed culvert)."
                )
        _check_choices(gdf, "direction", _DIRECTIONS)
        _check_choices(gdf, "shape", _SHAPES)

        # Drop the structures outside of the model region. A structure links
        # the cells at its two ends: these must be in the model. The line
        # between them may cross cells that are not (a culvert under land that
        # was cut from the grid).
        region = self.model.region.union_all()
        ends = [
            gpd.GeoSeries(
                [Point(line.coords[i]) for line in gdf.geometry],
                index=gdf.index,
                crs=gdf.crs,
            )
            for i in (0, -1)
        ]
        within = ends[0].within(region) & ends[1].within(region)

        if within.any():
            if not within.all():
                removed = gdf[~within]
                gdf = gdf[within]
                logger.info(
                    "Some of the drainage structures fall out of model domain. Removing structures: "
                    + str(
                        removed.name.values
                        if "name" in removed
                        else removed.index.values
                    )
                )
        else:
            raise ValueError("None of drainage structures fall within model domain.")

        if merge and not self.data.empty:
            gdf0 = self.data
            gdf = gpd.GeoDataFrame(pd.concat([gdf0, gdf], ignore_index=True))
            logger.info("Adding new drainage structures to existing ones.")

        self._data = gdf.reset_index(drop=True)

    @hydromt_step
    def create(
        self,
        locations: Union[str, Path, gpd.GeoDataFrame],
        stype: str = "pump",
        discharge: float = 0.0,
        flow_coef: float = None,
        width: float = 10.0,
        *,
        height: float = 2.0,
        sill_elevation: float = 0.0,
        mannings_n: float = None,
        invert_1: float = 0.0,
        invert_2: float = 0.0,
        submergence_ratio: float = 0.67,
        opening_duration: float = None,
        closing_duration: float = None,
        rules: list = None,
        merge: bool = True,
        direction: str = None,
        shape: str = None,
        diameter: float = None,
        length: float = None,
        alpha: float = None,
        manning_n: float = None,
        closing_time: float = None,
        zmin: float = None,
        zmax: float = None,
        **kwargs,
    ):
        """Create drainage structures of any type: pumps, culverts or gates.

        This is the general method, for input with mixed types (a ``type``
        column) and for editors. For one type of structure,
        :meth:`create_pump`, :meth:`create_culvert_simple`,
        :meth:`create_culvert` and :meth:`create_gate` have only the
        arguments of that type and check that the required ones are given.

        The arguments after ``width`` are keyword-only: their order is not
        that of the former version.

        Adds model layer:

        * **drn** geom: drainage pump, culvert, or gate

        Parameters
        ----------
        locations : str, Path
            Path, data source name, or geopandas object to structure line geometry file.
            The line should consist of only 2 points (else first and last points are used),
            ordered from up to downstream. Optional columns, which take precedence over
            the arguments below: "type" (1 pump, 2 simple culvert, 3 check valve, 4 gate,
            5 detailed culvert), "name", any parameter column of :attr:`data`
            (e.g. "q", "flow_coef", "width", "rules"), and "discharge": the pump discharge or, for
            a simple culvert or check valve, its flow coefficient. The former columns
            "par1" .. "par6" are still accepted with a warning.
        stype : {'pump', 'culvert_simple', 'culvert', 'gate', 'valve', 'check_valve'}, optional
            Structure type, by default "pump". Legacy aliases ``valve`` and ``check_valve``
            resolve to ``culvert_simple`` with ``direction="positive"``.
        discharge : float, optional
            Pump discharge (m3/s), by default 0.0.
        flow_coef : float, optional
            Flow (discharge) coefficient of a culvert or gate. By default 0.5
            for a simple culvert (as before; it depends on the size of the
            culvert, so give it), and the SFINCS default for the others: 0.6
            for a detailed culvert, 1.0 for a gate.
        width : float, optional
            Gate width or culvert width (m), by default 10.0.
        height : float, optional
            Detailed culvert height (m), by default 2.0.
        sill_elevation : float, optional
            Gate sill elevation (m), by default 0.0.
        mannings_n : float, optional
            Manning's n of the gate sill or the culvert barrel. By default the
            SFINCS default: 0.024 for a gate, 0.013 for a detailed culvert.
        invert_1, invert_2 : float, optional
            Detailed culvert invert elevations at the two endpoints (m), by default 0.0.
        submergence_ratio : float, optional
            Detailed culvert submergence ratio, by default 0.67.
        opening_duration, closing_duration : float, optional
            Time (s) a structure takes to open and to close. By default the
            SFINCS default: 600 s for a gate, 0 s (at once) for the other types.
        rules : list of dict, optional
            Ordered control rules, each an
            ``{"operation": "open"/"close"/"hold", "when": "<expr>"}`` dict.
            Rules are evaluated in order; the first whose ``when`` expression
            fires wins. By default no rules (structure stays fully open).
        merge : bool, optional
            If True, merge with existing drainage locations, by default True.
        direction : {'both', 'positive', 'negative'}, optional
            Flow direction of a culvert: both ways (default), only from the
            first to the second point, or only the other way.
        shape : {'rectangular', 'circular'}, optional
            Barrel shape of a detailed culvert, by default "rectangular"
            (``width`` and ``height``); "circular" uses ``diameter``.
        diameter : float, optional
            Barrel diameter (m) of a circular detailed culvert.
        length : float, optional
            Barrel length (m) of a detailed culvert, for the friction loss.
            By default 0.0 (no friction loss).
        alpha, manning_n, closing_time, zmin, zmax : float, optional
            Deprecated names, still accepted with a warning: ``alpha`` is now
            ``flow_coef``, ``manning_n`` is ``mannings_n``, ``closing_time`` sets
            both ``opening_duration`` and ``closing_duration``, and
            ``zmin`` / ``zmax`` become the gate rules
            ``open when z1>zmin & z1<zmax`` and ``close when z1<zmin | z1>zmax``
            (unless ``rules`` is given).
        """

        # Deprecated argument names (hydromt_sfincs < 2.1)
        old_names = {
            "alpha": (alpha, "flow_coef"),
            "manning_n": (manning_n, "mannings_n"),
            "closing_time": (closing_time, "opening_duration / closing_duration"),
            "zmin": (zmin, "rules"),
            "zmax": (zmax, "rules"),
        }
        used = [
            f"'{k}' (use '{new}')" for k, (v, new) in old_names.items() if v is not None
        ]
        if used:
            warnings.warn(
                "drainage_structures.create: deprecated argument(s) "
                + ", ".join(used)
                + "; they will be removed in a future version.",
                DeprecationWarning,
                stacklevel=2,
            )
        if alpha is not None:
            flow_coef = alpha
        if manning_n is not None:
            mannings_n = manning_n
        if closing_time is not None:
            opening_duration = closing_time
            closing_duration = closing_time
        if (zmin is not None or zmax is not None) and rules is None:
            # the legacy gate: open while the water level is between zmin and zmax
            lower = 0.0 if zmin is None else float(zmin)
            upper = 1.0 if zmax is None else float(zmax)
            rules = _legacy_gate_rules(lower, upper, timed=False)

        stype = stype.lower()
        svalues = {
            "pump": (1, ""),
            "culvert_simple": (2, "both"),
            "culvert": (5, "both"),
            "valve": (2, "positive"),
            "check_valve": (2, "positive"),
            "gate": (4, ""),
        }
        if stype not in svalues:
            raise ValueError("stype must be one of " + ", ".join(sorted(svalues)) + ".")
        if direction is not None and str(direction).lower() not in _DIRECTIONS:
            raise ValueError(f"direction must be one of {_DIRECTIONS}.")
        if shape is not None and str(shape).lower() not in _SHAPES:
            raise ValueError(f"shape must be one of {_SHAPES}.")

        # read, clip and reproject
        gdf_in = self.data_catalog.get_geodataframe(
            locations, geom=self.model.region, **kwargs
        ).to_crs(self.model.crs)

        # Input in the form of the former version: a "discharge" or "par1" ..
        # "par6" column, or one of the deprecated arguments
        par_columns = [c for c in gdf_in.columns if c in _LEGACY_PAR_COLUMNS]
        if par_columns:
            warnings.warn(
                "drainage_structures.create: the columns "
                + ", ".join(par_columns)
                + " are deprecated; use the named parameter columns "
                "(e.g. 'q', 'flow_coef', 'width') instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        legacy_input = bool(used) or bool(par_columns) or "discharge" in gdf_in.columns
        if stype == "culvert" and legacy_input and "type" not in gdf_in.columns:
            # "culvert" was the lumped one-coefficient culvert, which is now
            # "culvert_simple"; "culvert" is the detailed culvert of SFINCS v2026.02
            warnings.warn(
                "drainage_structures.create: stype 'culvert' with a discharge / par1 "
                "column or a deprecated argument is read as 'culvert_simple' (the "
                "former meaning of 'culvert'). Use stype='culvert_simple'; 'culvert' "
                "is now the detailed culvert.",
                DeprecationWarning,
                stacklevel=2,
            )
            stype = "culvert_simple"
        t, default_direction = svalues[stype]

        # multi to single lines
        lines = gdf_in.explode(column="geometry").reset_index(drop=True)
        # start [0] and end [1] points → simple two-point LineString
        endpoints = lines.boundary.explode(index_parts=True).unstack()
        geom = endpoints.apply(lambda x: LineString(x.values.tolist()), axis=1)
        lines = lines.reset_index(drop=True).set_geometry(geom.reset_index(drop=True))

        # Build the new-schema gdf with defaults, then overwrite per row.
        n = len(lines)
        if "type" in lines.columns:
            types = [t if pd.isna(v) else int(v) for v in lines["type"].values]
        else:
            types = [t] * n
        unknown = sorted({v for v in types if v not in (1, 2, 3, 4, 5)})
        if unknown:
            raise ValueError(
                f"Unsupported drainage structure type(s) {unknown} in the 'type' "
                "column; expected 1 (pump), 2 (simple culvert), 3 (check valve), "
                "4 (gate) or 5 (detailed culvert)."
            )
        # the former check valve (type 3) is a simple culvert that flows one way
        one_way = [v == 3 for v in types]
        types = [2 if v == 3 else v for v in types]
        if "name" in lines.columns:
            names = ["" if pd.isna(v) else str(v) for v in lines["name"].values]
        else:
            names = ["" for _ in range(n)]

        gdf = gpd.GeoDataFrame(
            {"name": names, "type": list(types)},
            geometry=lines.geometry.values,
            crs=self.model.crs,
        )
        self._set_defaults(gdf)

        # The arguments, per type: only the values of that type are written,
        # and an argument that is not given leaves the default.
        def assign(idx: int, **values) -> None:
            for col, value in values.items():
                if value is not None:
                    gdf.at[idx, col] = (
                        str(value).lower() if isinstance(value, str) else float(value)
                    )

        for idx in range(n):
            row_t = int(gdf.at[idx, "type"])
            assign(
                idx,
                opening_duration=opening_duration,
                closing_duration=closing_duration,
            )
            if row_t == 1:
                assign(idx, q=discharge)
            elif row_t == 2:
                assign(
                    idx,
                    flow_coef=flow_coef,
                    direction=(
                        "positive"
                        if one_way[idx]
                        else direction or default_direction or "both"
                    ),
                )
            elif row_t == 4:
                assign(
                    idx,
                    flow_coef=flow_coef,
                    width=width,
                    sill_elevation=sill_elevation,
                    mannings_n=mannings_n,
                )
            elif row_t == 5:
                assign(
                    idx,
                    flow_coef=flow_coef,
                    direction=direction or default_direction or "both",
                    shape=shape,
                    width=width,
                    height=height,
                    diameter=diameter,
                    length=length,
                    mannings_n=mannings_n,
                    invert_1=invert_1,
                    invert_2=invert_2,
                    submergence_ratio=submergence_ratio,
                )
            gdf.at[idx, "rules"] = [dict(r) for r in rules] if rules else []

        # Values per structure in the form of the former version
        if "discharge" in lines.columns or par_columns:
            _apply_legacy_columns(gdf, lines)

        # A value in a column of the input goes before the argument; rows
        # without a value in the column keep the argument (or default).
        for col in _DEFAULTS:
            if col in lines.columns:
                values = lines[col]
                given = values.notna().values
                if given.any():
                    gdf.loc[given, col] = values.values[given]
        # the former check valve (type 3) flows one way, whatever the column says
        if any(one_way):
            gdf.loc[one_way, "direction"] = "positive"
        # ... and its rules: a row that has a list of rules in the column (also an
        # empty one) keeps it, e.g. when the structures of this component are
        # passed in again after an edit. Rows without a value use the argument.
        if "rules" in lines.columns:
            for idx in range(n):
                stored = lines["rules"].iloc[idx]
                if isinstance(stored, str) and stored.strip():
                    stored = json.loads(stored)  # as written to the gis file
                if isinstance(stored, list):
                    gdf.at[idx, "rules"] = [dict(r) for r in stored]

        self.set(gdf, merge=merge)
        if self.model.config.get("drnfile") is None:
            # a new model gets the TOML file, see write()
            self.model.config.set(
                "drnfile",
                (
                    self._filename
                    if self._format == "legacy"
                    else _toml_name(self._filename)
                ),
            )

    @hydromt_step
    def create_pump(
        self,
        locations: Union[str, Path, gpd.GeoDataFrame],
        discharge: float = None,
        rules: list = None,
        merge: bool = True,
        **kwargs,
    ):
        """Create drainage pumps.

        A pump moves the discharge from the first to the second point of its
        line. The discharge is required: give it here for all pumps, or per
        pump in a ``q`` column of ``locations`` (a value in the column goes
        before the argument).

        Parameters
        ----------
        locations : str, Path, geopandas.GeoDataFrame
            Path, data source name, or geopandas object with the lines of the
            pumps, from intake to outfall (the first and last point are used).
        discharge : float, optional
            Pump discharge (m3/s). Required, unless every pump has a value
            in a ``q`` column.
        rules : list of dict, optional
            Ordered control rules, each an
            ``{"operation": "open"/"close"/"hold", "when": "<expr>"}`` dict,
            e.g. to switch the pump on above a water level. By default no
            rules: the pump is always on.
        merge : bool, optional
            If True (default), add to the existing drainage structures.
        **kwargs
            Passed to ``data_catalog.get_geodataframe``.

        See Also
        --------
        create_culvert_simple, create_culvert, create_gate, create
        """
        self._create_type(
            locations,
            stype="pump",
            required={"discharge": (discharge, ("q", "discharge", "par1"))},
            merge=merge,
            kwargs=kwargs,
            discharge=discharge,
            rules=rules,
        )

    @hydromt_step
    def create_culvert_simple(
        self,
        locations: Union[str, Path, gpd.GeoDataFrame],
        flow_coef: float = None,
        direction: str = "both",
        rules: list = None,
        merge: bool = True,
        **kwargs,
    ):
        """Create simple culverts (one lumped flow coefficient).

        The discharge is ``flow_coef * sqrt(dh)``, with ``dh`` the water
        level difference between the two points. With
        ``direction="positive"`` this is a check valve. The flow coefficient
        is required: give it here for all culverts, or per culvert in a
        ``flow_coef`` column of ``locations`` (a value in the column goes
        before the argument).

        Parameters
        ----------
        locations : str, Path, geopandas.GeoDataFrame
            Path, data source name, or geopandas object with the lines of the
            culverts (the first and last point are used).
        flow_coef : float, optional
            Lumped flow coefficient (m3/s at 1 m water level difference).
            Required, unless every culvert has a value in a ``flow_coef``
            column.
        direction : {'both', 'positive', 'negative'}, optional
            Flow both ways (default), only from the first to the second
            point, or only the other way.
        rules : list of dict, optional
            Ordered control rules, each an
            ``{"operation": "open"/"close"/"hold", "when": "<expr>"}`` dict.
            By default no rules: the culvert is always open.
        merge : bool, optional
            If True (default), add to the existing drainage structures.
        **kwargs
            Passed to ``data_catalog.get_geodataframe``.

        See Also
        --------
        create_pump, create_culvert, create_gate, create
        """
        self._create_type(
            locations,
            stype="culvert_simple",
            required={"flow_coef": (flow_coef, ("flow_coef", "discharge", "par1"))},
            merge=merge,
            kwargs=kwargs,
            flow_coef=flow_coef,
            direction=direction,
            rules=rules,
        )

    @hydromt_step
    def create_culvert(
        self,
        locations: Union[str, Path, gpd.GeoDataFrame],
        invert_1: float = None,
        invert_2: float = None,
        width: float = None,
        height: float = None,
        diameter: float = None,
        shape: str = "rectangular",
        length: float = None,
        mannings_n: float = None,
        flow_coef: float = None,
        direction: str = "both",
        rules: list = None,
        merge: bool = True,
        **kwargs,
    ):
        """Create detailed culverts (barrel with a shape and invert levels).

        Needs SFINCS v2026.02 or later. Required are the invert levels and
        the size of the barrel: ``width`` and ``height`` for a rectangular
        barrel, ``diameter`` for a circular one. Give them here for all
        culverts, or per culvert in a column of ``locations`` with the same
        name (a value in the column goes before the argument).

        Parameters
        ----------
        locations : str, Path, geopandas.GeoDataFrame
            Path, data source name, or geopandas object with the lines of the
            culverts (the first and last point are used).
        invert_1, invert_2 : float, optional
            Invert level (m, datum of the bed levels) at the first and at
            the second point. Required.
        width, height : float, optional
            Width and height (m) of a rectangular barrel. Required for
            ``shape="rectangular"``.
        diameter : float, optional
            Diameter (m) of a circular barrel. Required for
            ``shape="circular"``.
        shape : {'rectangular', 'circular'}, optional
            Shape of the barrel, by default "rectangular".
        length : float, optional
            Length (m) of the barrel, for the friction loss. SFINCS default:
            0.0 (no friction loss, i.e. an orifice).
        mannings_n : float, optional
            Manning's n of the barrel. SFINCS default: 0.013 (concrete).
        flow_coef : float, optional
            Discharge coefficient. SFINCS default: 0.6.
        direction : {'both', 'positive', 'negative'}, optional
            Flow both ways (default), only from the first to the second
            point, or only the other way.
        rules : list of dict, optional
            Ordered control rules, each an
            ``{"operation": "open"/"close"/"hold", "when": "<expr>"}`` dict.
            By default no rules: the culvert is always open.
        merge : bool, optional
            If True (default), add to the existing drainage structures.
        **kwargs
            Passed to ``data_catalog.get_geodataframe``.

        See Also
        --------
        create_pump, create_culvert_simple, create_gate, create
        """
        self._create_type(
            locations,
            stype="culvert",
            required={
                "invert_1": (invert_1, ("invert_1",)),
                "invert_2": (invert_2, ("invert_2",)),
            },
            # which of these is required follows from the shape of each culvert
            barrel={"width": width, "height": height, "diameter": diameter},
            merge=merge,
            kwargs=kwargs,
            invert_1=invert_1,
            invert_2=invert_2,
            width=width,
            height=height,
            diameter=diameter,
            shape=shape,
            length=length,
            mannings_n=mannings_n,
            flow_coef=flow_coef,
            direction=direction,
            rules=rules,
        )

    @hydromt_step
    def create_gate(
        self,
        locations: Union[str, Path, gpd.GeoDataFrame],
        width: float = None,
        sill_elevation: float = None,
        mannings_n: float = None,
        flow_coef: float = None,
        opening_duration: float = None,
        closing_duration: float = None,
        rules: list = None,
        merge: bool = True,
        **kwargs,
    ):
        """Create gates (an opening with a sill, operated by control rules).

        Needs SFINCS v2026.02 or later. The width and the sill elevation are
        required: give them here for all gates, or per gate in a column of
        ``locations`` with the same name (a value in the column goes before
        the argument).

        Parameters
        ----------
        locations : str, Path, geopandas.GeoDataFrame
            Path, data source name, or geopandas object with the lines of the
            gates (the first and last point are used).
        width : float, optional
            Width of the gate (m). Required.
        sill_elevation : float, optional
            Elevation of the sill (m, datum of the bed levels). Required.
        mannings_n : float, optional
            Manning's n of the sill. SFINCS default: 0.024.
        flow_coef : float, optional
            Discharge coefficient for additional losses. SFINCS default: 1.0
            (no extra loss).
        opening_duration, closing_duration : float, optional
            Time (s) the gate takes to open and to close. SFINCS default:
            600 s.
        rules : list of dict, optional
            Ordered control rules, each an
            ``{"operation": "open"/"close"/"hold", "when": "<expr>"}`` dict,
            e.g. ``[{"operation": "close", "when": "z2>1.5"},
            {"operation": "open", "when": "z2<1.0"}]``. The first rule whose
            ``when`` expression is true sets the target; when none is, the
            gate stays as it is. By default no rules: the gate is always
            open.
        merge : bool, optional
            If True (default), add to the existing drainage structures.
        **kwargs
            Passed to ``data_catalog.get_geodataframe``.

        See Also
        --------
        create_pump, create_culvert_simple, create_culvert, create
        """
        self._create_type(
            locations,
            stype="gate",
            required={
                "width": (width, ("width", "par1")),
                "sill_elevation": (sill_elevation, ("sill_elevation", "par2")),
            },
            merge=merge,
            kwargs=kwargs,
            width=width,
            sill_elevation=sill_elevation,
            mannings_n=mannings_n,
            flow_coef=flow_coef,
            opening_duration=opening_duration,
            closing_duration=closing_duration,
            rules=rules,
        )

    def _create_type(
        self,
        locations: Union[str, Path, gpd.GeoDataFrame],
        stype: str,
        required: dict,
        merge: bool,
        kwargs: dict,
        barrel: dict = None,
        **settings,
    ) -> None:
        """Shared part of the create methods for one structure type.

        Checks, before any default is filled in, that every structure has
        the required settings: ``required`` maps the name of a setting to
        its argument value and the columns of the input that can hold it.
        ``barrel`` holds the size arguments of a detailed culvert, of which
        the required ones depend on the shape. Then :meth:`create` does the
        work, with the type fixed.
        """
        code = _TYPE_CODES[stype]
        gdf = self.data_catalog.get_geodataframe(
            locations, geom=self.model.region, **kwargs
        ).copy()

        # The input cannot make this another type of structure
        if "type" in gdf.columns:
            other = gdf["type"].notna() & (gdf["type"] != code)
            if other.any():
                raise ValueError(
                    f"The 'type' column of the input has other types than {code} "
                    f"({stype}): {sorted(set(gdf.loc[other, 'type'].tolist()), key=str)}. "
                    "Use create() for input with mixed types."
                )
        gdf["type"] = code

        def missing(value, columns: tuple) -> pd.Series:
            """Rows that have no value for a setting."""
            if value is not None:
                return pd.Series(False, index=gdf.index)
            has = pd.Series(False, index=gdf.index)
            for col in columns:
                if col in gdf.columns:
                    has |= gdf[col].notna()
            return ~has

        problems = []
        for name, (value, columns) in required.items():
            if missing(value, columns).any():
                problems.append(name)
        if barrel is not None:
            _check_choices(gdf, "shape", _SHAPES)
            shape = settings.get("shape") or "rectangular"
            shapes = pd.Series(str(shape).lower(), index=gdf.index)
            if "shape" in gdf.columns:
                given = gdf["shape"].notna()
                shapes[given] = gdf.loc[given, "shape"].astype(str).str.lower()
            circular = shapes == "circular"
            for name, rows in (
                ("width", ~circular),
                ("height", ~circular),
                ("diameter", circular),
            ):
                if (missing(barrel[name], (name,)) & rows).any():
                    problems.append(name)
        if problems:
            raise ValueError(
                f"drainage_structures.create_{stype}: no value for "
                + ", ".join(f"'{p}'" for p in problems)
                + ". Give it as argument, or for every structure in a column "
                "of the input."
            )

        self.create(
            gdf,
            stype=stype,
            merge=merge,
            **{k: v for k, v in settings.items() if v is not None},
        )

    def delete(
        self,
        index: Union[list, int],
    ):
        """Remove one or more drainage structures.

        Parameters
        ----------
        index: list, int
            Specify drainage structures to be dropped from GeoDataFrame.
            If int, drop a single drainage structure based on index.
            If list, drop multiple drainage structures based on index.
        """
        if isinstance(index, int):
            index = [index]

        if max(index) > (len(self.data) - 1) or min(index) < 0:
            raise ValueError("One of the indices exceeds length of index range!")

        self._data = self.data.drop(index).reset_index(drop=True)
        logger.info("Dropping line(s) from drainage structures")

        if self.data.empty:
            logger.warning("All drainage structures have been removed!")
            self.model.config.set("drnfile", None)

    def clear(self):
        """Clean GeoDataFrame with drainage structures."""
        self._data = gpd.GeoDataFrame()
        self.model.config.set("drnfile", None)


# ----- helpers ----------------------------------------------------------


def _check_choices(gdf: gpd.GeoDataFrame, column: str, choices: tuple) -> None:
    """Raise a ValueError for a value in ``column`` that is not one of ``choices``.

    Rows without a value (None, NaN or an empty string) are not checked.
    """
    if column not in gdf.columns:
        return
    values = gdf[column].dropna().astype(str).str.strip().str.lower()
    bad = sorted(set(values[(values != "") & ~values.isin(choices)]))
    if bad:
        raise ValueError(
            f"Unsupported {column}(s) {bad} for drainage structures; expected one "
            f"of {', '.join(choices)}."
        )


def _is_toml(filename: Path) -> bool:
    """Whether a drainage structures file is in the TOML format.

    As SFINCS does: a file that parses as TOML and has a ``src_structure``
    key is the TOML format, anything else the legacy fixed-column format.
    """
    try:
        with open(filename, "rb") as f:
            doc = tomllib.load(f)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError):
        return False
    return isinstance(doc, dict) and "src_structure" in doc


def _toml_name(name: str) -> str:
    """File name of the TOML file next to a legacy file name.

    As SFINCS does when it converts a legacy file: ``sfincs.drn`` becomes
    ``sfincs.toml.drn``; a name without ``.drn`` gets ``.toml`` appended.
    """
    if name.lower().endswith(_TOML_SUFFIX):
        return name
    if name.lower().endswith(".drn"):
        return name[:-4] + _TOML_SUFFIX
    return name + ".toml"


def _legacy_gate_rules(par4: float, par5: float, timed: bool) -> list:
    """Rules of a gate of the legacy file, as SFINCS converts them.

    A gate of legacy type 4 is open while the water level ``z1`` is between
    ``par4`` (zmin) and ``par5`` (zmax), and closes outside that window. A
    gate of legacy type 5 (``timed``) is closed from time ``par4`` to
    ``par5`` (s since the reference time) and open otherwise.
    """
    if timed:
        return [
            {"operation": "open", "when": f"t<{par4} | t>={par5}"},
            {"operation": "close", "when": f"t>={par4} & t<{par5}"},
        ]
    return [
        {"operation": "open", "when": f"z1>{par4} & z1<{par5}"},
        {"operation": "close", "when": f"z1<{par4} | z1>{par5}"},
    ]


def _apply_legacy_columns(gdf: gpd.GeoDataFrame, source: gpd.GeoDataFrame) -> None:
    """Copy per-structure values given in the former column names into ``gdf``.

    ``source`` has the same rows as ``gdf``. Its ``discharge`` column (an alias
    of ``par1``) and ``par1`` .. ``par6`` columns are read as in the legacy
    fixed-column file: the pump discharge; the flow coefficient of a simple
    culvert; and for a gate the width, sill elevation, Manning's n, the water
    level window in which it is open (``par4``, ``par5``) and the closing time.
    Missing values are left alone.
    """

    def value(idx, column):
        if column == "par1" and "par1" not in source.columns:
            column = "discharge"
        if column not in source.columns:
            return None
        v = source[column].iloc[idx]
        return None if pd.isna(v) else float(v)

    for idx in range(len(gdf)):
        t = int(gdf.at[idx, "type"])
        par1 = value(idx, "par1")
        if t == 1:
            if par1 is not None:
                gdf.at[idx, "q"] = par1
        elif t == 2:
            if par1 is not None:
                gdf.at[idx, "flow_coef"] = par1
        elif t == 4:
            for column, name in (
                ("par1", "width"),
                ("par2", "sill_elevation"),
                ("par3", "mannings_n"),
            ):
                v = value(idx, column)
                if v is not None:
                    gdf.at[idx, name] = v
            zmin, zmax = value(idx, "par4"), value(idx, "par5")
            if zmin is not None and zmax is not None:
                gdf.at[idx, "rules"] = _legacy_gate_rules(zmin, zmax, timed=False)
            closing = value(idx, "par6")
            if closing is not None:
                gdf.at[idx, "closing_duration"] = closing
                gdf.at[idx, "opening_duration"] = closing
