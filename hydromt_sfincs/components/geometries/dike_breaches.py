import json
import logging
from collections.abc import Mapping
from datetime import datetime
from os.path import join
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import tomli_w
import tomllib
from shapely.geometry import LineString, Point

from hydromt import hydromt_step
from hydromt.model.components import ModelComponent

from hydromt_sfincs import writers
from hydromt_sfincs.components.geometries.drainage_structures import _RULE_OPERATIONS

if TYPE_CHECKING:
    from hydromt_sfincs.sfincs import SfincsModel

__all__ = ["SfincsDikeBreaches"]

logger = logging.getLogger(f"hydromt.{__name__}")


# Breach parameters that SFINCS requires for every dike breach.
_REQUIRED = ("z_crest", "z_min", "B0", "t0")

# Default values of the other columns. The observation points are NaN when
# they are not set: SFINCS then uses src_1 and src_2.
_DEFAULTS: dict = {
    "t_breach": 0.0,
    "dike_core": 1,
    "submergence_ratio": 0.667,
    "obs_1_x": np.nan,
    "obs_1_y": np.nan,
    "obs_2_x": np.nan,
    "obs_2_y": np.nan,
}

# Dike core materials (critical flow velocity uc of Verheij & Van der Knaap)
_DIKE_CORES = {1: "sand", 2: "clay"}


class SfincsDikeBreaches(ModelComponent):
    """SFINCS dike breach component.

    Manages dike breaches that develop in two phases, following Verheij &
    Van der Knaap (2003). A breach is stored as a LineString from ``src_1`` to
    ``src_2`` and written to the TOML dike breach file (``dkbfile``) as a
    ``[[src_structure]]`` entry with ``type = "dike_breach"``. This needs
    SFINCS v2026.02 or later, where dike breaches are a prototype.

    ``src_1`` (and ``obs_1``) is on the side the flood water comes from, for
    example the river or the sea; ``src_2`` (and ``obs_2``) is on the side that
    floods, for example the polder. A breach moves water between these two
    points and does not change the bed level: the dike itself has to be in the
    model, in the topography or as a weir.

    Phase 1: from ``t_breach`` the crest drops linearly from ``z_crest`` to
    ``z_min`` in ``t0`` seconds, at the fixed width ``B0``.

    Phase 2: the crest stays at ``z_min`` and the breach widens, as long as the
    water level at ``obs_1`` is higher than at ``obs_2``.

    The columns of :attr:`data` are ``name``, ``z_crest``, ``z_min``, ``B0``,
    ``t_breach``, ``t0``, ``dike_core``, ``submergence_ratio``, ``obs_1_x``,
    ``obs_1_y``, ``obs_2_x``, ``obs_2_y`` and ``rules``.
    """

    def __init__(self, model: "SfincsModel"):
        self._filename: str = "sfincs.dkb"
        self._data: gpd.GeoDataFrame = None
        super().__init__(model=model)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def data(self) -> gpd.GeoDataFrame:
        """Dike breaches as a GeoDataFrame."""
        if self._data is None:
            self._initialize()
        return self._data

    @property
    def gdf(self) -> gpd.GeoDataFrame:
        """Alias for :attr:`data`."""
        return self.data

    @property
    def nr_lines(self) -> int:
        """Number of dike breaches."""
        if hasattr(self.data, "index"):
            return len(self.data.index)
        return 0

    @property
    def list_names(self) -> list:
        """Names of the dike breaches, as they are written to the file."""
        if self.data.empty:
            return []
        return [_name(row, i) for i, (_, row) in enumerate(self.data.iterrows())]

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def read(self, filename: str | Path = None) -> None:
        """Read the dike breaches from the TOML dike breach file.

        The file name is taken from ``dkbfile`` in the config if not given.
        Only ``[[src_structure]]`` entries with ``type = "dike_breach"`` are
        read; other entries are skipped with a warning.
        """
        self.root._assert_read_mode()

        abs_file_path = self.model.config.get_set_file_variable(
            "dkbfile", value=filename
        )
        if abs_file_path is None:
            return
        if not abs_file_path.exists():
            raise FileNotFoundError(f"Dike breach file not found: {abs_file_path}")

        try:
            with open(abs_file_path, "rb") as f:
                doc = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise ValueError(
                f"Dike breach file {abs_file_path} is not valid TOML: {e}"
            ) from e

        structs = doc.get("src_structure", []) or []
        if not isinstance(structs, list) or not all(
            isinstance(e, Mapping) for e in structs
        ):
            raise ValueError(
                f"'src_structure' in {abs_file_path} must be an array of tables "
                "([[src_structure]])."
            )
        entries = [
            e for e in structs if str(e.get("type", "")).lower() == "dike_breach"
        ]
        if len(entries) < len(structs):
            logger.warning(
                "Skipping %d entries of %s that are not of type 'dike_breach'.",
                len(structs) - len(entries),
                abs_file_path,
            )
        if not entries:
            # the file has no dike breaches: neither has the component
            self._data = gpd.GeoDataFrame()
            return

        rows = []
        for i, entry in enumerate(entries):
            for key in ("src_1", "src_2") + _REQUIRED:
                if key not in entry:
                    raise ValueError(
                        f"Dike breach {entry.get('name', i + 1)!r} in "
                        f"{abs_file_path} has no '{key}'."
                    )
            row = {
                "name": str(entry.get("name", "") or ""),
                "geometry": LineString(
                    [
                        (float(entry["src_1"][0]), float(entry["src_1"][1])),
                        (float(entry["src_2"][0]), float(entry["src_2"][1])),
                    ]
                ),
            }
            for key in _REQUIRED:
                row[key] = float(entry[key])
            row["t_breach"] = float(entry.get("t_breach", _DEFAULTS["t_breach"]))
            # checked in set(), before it is made an integer
            row["dike_core"] = entry.get("dike_core", _DEFAULTS["dike_core"])
            row["submergence_ratio"] = float(
                entry.get("submergence_ratio", _DEFAULTS["submergence_ratio"])
            )
            for obs in ("obs_1", "obs_2"):
                xy = entry.get(obs)
                row[f"{obs}_x"] = float(xy[0]) if xy is not None else np.nan
                row[f"{obs}_y"] = float(xy[1]) if xy is not None else np.nan
            # Rules: the ordered "rule" array of {operation, when} tables. Files
            # of the first prototype had scalar rules_open / rules_close keys.
            rules = _clean_rules(entry.get("rule"), row["name"] or i + 1)
            if not rules:
                for operation in ("open", "close"):
                    when = str(entry.get(f"rules_{operation}", "") or "").strip()
                    if when:
                        rules.append({"operation": operation, "when": when})
            row["rules"] = rules
            rows.append(row)

        gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=self.model.crs)
        self.set(gdf, merge=False)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def write(self, filename: str | Path = None) -> None:
        """Write the dike breaches to the TOML dike breach file.

        The file (``sfincs.dkb`` by default) is referenced by ``dkbfile`` in
        the config and holds one ``[[src_structure]]`` entry with
        ``type = "dike_breach"`` per breach. SFINCS reads it next to the
        drainage structures file (``drnfile``), if there is one.
        """
        self.root._assert_write_mode()

        if self.data.empty:
            logger.debug("No dike breaches to write.")
            return

        abs_file_path = self.model.config.get_set_file_variable(
            key="dkbfile", value=filename, default=self._filename
        )
        abs_file_path.parent.mkdir(parents=True, exist_ok=True)

        # One [[src_structure]] table per dike breach
        tables: list[dict] = []
        for i, (_, row) in enumerate(self.data.iterrows()):
            coords = list(row.geometry.coords)
            entry: dict = {
                "name": _name(row, i),
                "type": "dike_breach",
                "src_1": [float(coords[0][0]), float(coords[0][1])],
                "src_2": [float(coords[-1][0]), float(coords[-1][1])],
            }
            # The observation points are only written when they are set
            for obs in ("obs_1", "obs_2"):
                x, y = float(row[f"{obs}_x"]), float(row[f"{obs}_y"])
                if not (np.isnan(x) or np.isnan(y)):
                    entry[obs] = [x, y]
            entry["z_crest"] = float(row["z_crest"])
            entry["z_min"] = float(row["z_min"])
            entry["t_breach"] = float(row["t_breach"])
            entry["t0"] = float(row["t0"])
            entry["B0"] = float(row["B0"])
            entry["dike_core"] = int(row["dike_core"])
            entry["submergence_ratio"] = float(row["submergence_ratio"])
            rules = _clean_rules(row["rules"], entry["name"])
            if rules:
                entry["rule"] = rules
            tables.append(entry)

        with open(abs_file_path, "wb") as f:
            tomli_w.dump({"src_structure": tables}, f)

        if self.model.write_gis:
            # GeoJSON fields cannot hold lists: the rules go in as a JSON string
            gis_gdf = self.data.copy()
            gis_gdf["rules"] = gis_gdf["rules"].apply(
                lambda r: json.dumps(r) if isinstance(r, list) else ""
            )
            writers.write_vector(
                gis_gdf,
                name="dkb",
                root=join(self.model.root.path, "gis"),
            )

    # ------------------------------------------------------------------
    # Set / delete / clear
    # ------------------------------------------------------------------

    def set(self, gdf: gpd.GeoDataFrame, merge: bool = True) -> None:
        """Set the dike breaches.

        Parameters
        ----------
        gdf : gpd.GeoDataFrame
            LineStrings (``src_1`` to ``src_2``) in the model CRS, with the
            columns ``z_crest``, ``z_min``, ``B0`` and ``t0``. The other columns
            of :attr:`data` are optional. The observation points
            (``obs_1_x``, ``obs_1_y``, ``obs_2_x``, ``obs_2_y``) are in the model
            CRS. Dike breaches that do not have both end points within the
            model domain are dropped.
        merge : bool
            If True, add to the existing dike breaches; if False, replace them.
        """
        if not gdf.geometry.type.isin(["LineString"]).all():
            raise ValueError("Dike breaches must be of type LineString.")
        if not gdf.crs == self.model.crs:
            raise ValueError(
                f"Dike breaches CRS {gdf.crs} does not match model CRS "
                f"{self.model.crs}."
            )
        missing = [col for col in _REQUIRED if col not in gdf.columns]
        if missing:
            raise ValueError(
                "Dike breaches need the columns " + ", ".join(missing) + "."
            )

        # Drop the dike breaches that do not have both end points in the model
        # region: SFINCS looks up the grid cell of src_1 and of src_2 and skips a
        # structure when one of them is not in an active cell. The line in
        # between may cross cells that were cut from the grid.
        region = self.model.region.union_all()
        ends = [
            gpd.GeoSeries(
                [Point(line.coords[k]) for line in gdf.geometry],
                index=gdf.index,
                crs=gdf.crs,
            )
            for k in (0, -1)
        ]
        within = ends[0].within(region) & ends[1].within(region)
        if not within.any():
            raise ValueError(
                "None of the dike breaches have both end points within the model domain."
            )
        if not within.all():
            removed = gdf[~within]
            logger.info(
                "Some dike breaches do not have both end points within the model "
                "domain and are removed: %s",
                list(removed["name"]) if "name" in gdf.columns else list(removed.index),
            )
            gdf = gdf[within]
        gdf = gdf.reset_index(drop=True)

        # Every column of the component, with its default where it is missing
        if "name" not in gdf.columns:
            gdf["name"] = ""
        gdf["name"] = [str(v) if isinstance(v, str) else "" for v in gdf["name"]]
        for col, default in _DEFAULTS.items():
            if col not in gdf.columns:
                gdf[col] = default
        stored = gdf["rules"] if "rules" in gdf.columns else [None] * len(gdf)
        gdf["rules"] = [
            _clean_rules(r, gdf["name"].iloc[i] or i + 1) for i, r in enumerate(stored)
        ]
        # the observation points as numbers, NaN where they are not set
        for col in ("obs_1_x", "obs_1_y", "obs_2_x", "obs_2_y"):
            gdf[col] = [np.nan if _is_missing(v) else v for v in gdf[col]]
        _validate(gdf)
        for col in ("obs_1_x", "obs_1_y", "obs_2_x", "obs_2_y"):
            gdf[col] = gdf[col].astype(float)
        gdf["dike_core"] = [int(v) for v in gdf["dike_core"]]
        # the columns of the component first, in a fixed order
        columns = ["name", *_REQUIRED, *_DEFAULTS, "rules"]
        others = [c for c in gdf.columns if c not in columns]
        gdf = gdf[columns + others]

        if merge and not self.data.empty:
            gdf = gpd.GeoDataFrame(
                pd.concat([self.data, gdf], ignore_index=True),
                crs=self.model.crs,
            )
            logger.info("Adding new dike breaches to existing ones.")

        self._data = gdf.reset_index(drop=True)

    def delete(self, index: Union[list, int]) -> None:
        """Remove one or more dike breaches.

        Parameters
        ----------
        index : int or list of int
            Row number(s) of the dike breaches to remove.
        """
        if isinstance(index, int):
            index = [index]
        if max(index) > len(self.data) - 1 or min(index) < 0:
            raise ValueError("One of the indices exceeds the valid index range.")
        self._data = self.data.drop(index).reset_index(drop=True)
        logger.info("Removed %d dike breach(es).", len(index))
        if self.data.empty:
            logger.warning("All dike breaches have been removed.")
            self.model.config.set("dkbfile", None)

    def clear(self) -> None:
        """Remove all dike breaches."""
        self._data = gpd.GeoDataFrame()
        self.model.config.set("dkbfile", None)

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------

    @hydromt_step
    def create(
        self,
        locations: Union[str, Path, gpd.GeoDataFrame],
        z_crest: float = None,
        z_min: float = None,
        B0: float = None,
        t0: float = None,
        t_breach: Union[float, int, str, datetime] = 0.0,
        dike_core: int = 1,
        submergence_ratio: float = 0.667,
        obs_1: Optional[Union[list, gpd.GeoDataFrame, str, Path]] = None,
        obs_2: Optional[Union[list, gpd.GeoDataFrame, str, Path]] = None,
        rules: list = None,
        merge: bool = True,
        **kwargs,
    ) -> None:
        """Create dike breaches.

        Adds model layer:

        * **dkb** geom: dike breach lines (``src_1`` to ``src_2``)

        Sets ``dkbfile`` in the config. This needs SFINCS v2026.02 or later.

        Parameters
        ----------
        locations : str, Path, or gpd.GeoDataFrame
            Path, data catalog name, or GeoDataFrame with the dike breach lines.
            A line runs from the side the flood water comes from (``src_1``,
            e.g. the river or the sea) to the side that floods (``src_2``, e.g.
            the polder); of a line with more than two points the first and last
            are used. Optional columns, which take precedence over the arguments
            below: "name" and any column of :attr:`data` (e.g. "z_crest",
            "B0", "t_breach", "rules"). A row without a value in a column gets
            the argument. The columns "obs_1_x", "obs_1_y", "obs_2_x" and
            "obs_2_y" are in the model CRS, also when the lines are in another
            CRS: they are not reprojected.
        z_crest : float
            Crest elevation of the dike before it breaches (m, same datum as
            the bed level). Required, here or as a column.
        z_min : float
            Lowest crest elevation of the breach, reached at the end of phase 1
            (m). Required, here or as a column.
        B0 : float
            Width of the breach in phase 1, and its width at the start of
            phase 2 (m). Required, here or as a column.
        t0 : float
            Duration of phase 1, in which the crest drops from ``z_crest`` to
            ``z_min`` (s). Required, here or as a column.
        t_breach : float, int, str, or datetime, optional
            Time at which the breach starts: seconds since ``tref``, or a date
            and time as a datetime or a string (``"YYYY-MM-DD HH:MM:SS"``), for
            which ``tref`` must be set in the model config. By default 0.0.
        dike_core : int, optional
            Material of the dike core: 1 = sand (critical flow velocity
            0.2 m/s), 2 = clay (0.5 m/s). By default 1.
        submergence_ratio : float, optional
            Ratio of the downstream to the upstream water depth above the
            breach crest from which the flow is submerged. By default 0.667.
        obs_1 : [x, y], GeoDataFrame, str, or Path, optional
            Point(s) where the water level on the ``src_1`` side is taken,
            for the discharge and for the widening of the breach. One
            ``[x, y]`` pair in the model CRS for all dike breaches, or a
            GeoDataFrame (or the path or data catalog name of one), which is
            reprojected to the model CRS, with one point per dike breach or
            one point for all. By default the first point of the line
            (``src_1``).
        obs_2 : [x, y], GeoDataFrame, str, or Path, optional
            Point(s) where the water level on the ``src_2`` side is taken, as
            ``obs_1``. By default the last point of the line (``src_2``).
        rules : list of dict, optional
            Ordered control rules, each an
            ``{"operation": "open"|"close"|"hold", "when": "<expression>"}``
            dict, as for the drainage structures: they scale the discharge
            through the breach. By default no rules.
        merge : bool, optional
            If True, add to the existing dike breaches, by default True.
        """
        # Read, clip and reproject the lines
        gdf_in = self.data_catalog.get_geodataframe(
            locations, geom=self.model.region, **kwargs
        ).to_crs(self.model.crs)

        # Single lines, of the first and the last point
        lines = gdf_in.explode(column="geometry").reset_index(drop=True)
        endpoints = lines.boundary.explode(index_parts=True).unstack()
        geom = endpoints.apply(lambda x: LineString(x.values.tolist()), axis=1)
        lines = lines.set_geometry(geom.reset_index(drop=True))
        n = len(lines)

        arguments = {
            "z_crest": z_crest,
            "z_min": z_min,
            "B0": B0,
            "t0": t0,
            "t_breach": t_breach,
            "dike_core": dike_core,
            "submergence_ratio": submergence_ratio,
        }
        missing = [
            key for key in _REQUIRED if arguments[key] is None and key not in lines
        ]
        if missing:
            raise ValueError(
                "dike_breaches.create: "
                + ", ".join(missing)
                + " must be given, as argument or as column of the locations."
            )

        gdf = gpd.GeoDataFrame(
            {"name": lines["name"].values if "name" in lines else [""] * n},
            geometry=lines.geometry.values,
            crs=self.model.crs,
        )

        # Columns in the input take precedence over the arguments; a row
        # without a value in the column gets the argument
        for col, value in arguments.items():
            values = [value] * n
            if col in lines:
                values = [value if _is_missing(v) else v for v in lines[col].tolist()]
            if col == "t_breach":
                values = [self._t_breach_to_seconds(v) for v in values]
            elif any(_is_missing(v) for v in values):
                raise ValueError(
                    f"dike_breaches.create: column {col} has rows without a value "
                    "and there is no argument to fill them."
                )
            # dike_core is checked in set(), before it is made an integer
            gdf[col] = values if col == "dike_core" else [float(v) for v in values]

        # Observation points, in the model CRS: a row with x and y in the
        # columns keeps them, the other rows get the argument
        for obs, coords in (
            ("obs_1", self._resolve_obs_points(obs_1, n)),
            ("obs_2", self._resolve_obs_points(obs_2, n)),
        ):
            xcol, ycol = f"{obs}_x", f"{obs}_y"
            xs = lines[xcol].tolist() if xcol in lines else [None] * n
            ys = lines[ycol].tolist() if ycol in lines else [None] * n
            points = []
            for i, (x, y) in enumerate(zip(xs, ys)):
                if _is_missing(x) != _is_missing(y):
                    raise ValueError(
                        f"dike_breaches.create: row {i + 1} of the locations has "
                        f"only one of {xcol} and {ycol}."
                    )
                if not _is_missing(x):
                    points.append((float(x), float(y)))
                elif coords is not None:
                    points.append(coords[i])
                else:
                    points.append((np.nan, np.nan))
            gdf[xcol] = [point[0] for point in points]
            gdf[ycol] = [point[1] for point in points]

        # Rules: a row that has a list of rules in the column (also an empty
        # one) keeps it, the other rows get the argument
        stored = lines["rules"].tolist() if "rules" in lines else [None] * n
        row_rules = []
        for value in stored:
            if isinstance(value, str) and value.strip():
                value = json.loads(value)  # as written to the gis file
            if _is_missing(value) or (isinstance(value, str) and not value.strip()):
                value = rules
            row_rules.append(value)
        # checked in set()
        gdf["rules"] = [
            list(value) if isinstance(value, (list, tuple)) else value
            for value in row_rules
        ]

        self.set(gdf, merge=merge)
        self.model.config.set("dkbfile", self._filename)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _initialize(self, skip_read: bool = False) -> None:
        if self._data is None:
            self._data = gpd.GeoDataFrame()
            if self.root.is_reading_mode() and not skip_read:
                self.read()

    def _resolve_obs_points(
        self,
        obs: Optional[Union[list, gpd.GeoDataFrame, str, Path]],
        n: int,
    ) -> Optional[list]:
        """Turn ``obs`` into a list of ``n`` ``(x, y)`` tuples, or ``None``.

        ``obs`` is ``None``, one ``[x, y]`` pair in the model CRS (used for all
        dike breaches), or a GeoDataFrame (or the path or data catalog name of one) with
        points, in any CRS: one per dike breach, or one for all.
        """
        if obs is None:
            return None

        if isinstance(obs, (list, tuple)) and len(obs) == 2:
            first, second = obs[0], obs[1]
            if isinstance(first, (int, float)) and isinstance(second, (int, float)):
                return [(float(first), float(second))] * n

        if isinstance(obs, (str, Path)):
            obs = self.data_catalog.get_geodataframe(obs, geom=self.model.region)

        if isinstance(obs, gpd.GeoDataFrame):
            if not obs.geometry.geom_type.isin(["Point"]).all():
                raise ValueError(
                    "obs_1/obs_2 GeoDataFrame must contain only Point geometries."
                )
            obs = obs.to_crs(self.model.crs)
            coords = [(float(geom.x), float(geom.y)) for geom in obs.geometry]
            if len(coords) == 1:
                return coords * n
            if len(coords) == n:
                return coords
            raise ValueError(
                f"obs GeoDataFrame has {len(coords)} rows but there are {n} dike "
                "breaches. Give either one row (for all) or one row per dike breach."
            )

        raise TypeError(
            "obs_1/obs_2 must be None, [x, y], a GeoDataFrame, or a str/Path; "
            f"got {type(obs)}."
        )

    def _t_breach_to_seconds(
        self, t_breach: Union[float, int, str, datetime, pd.Timestamp]
    ) -> float:
        """Convert ``t_breach`` to seconds since ``tref``.

        A number is taken as seconds since ``tref``. A datetime, or a string
        that :class:`pandas.Timestamp` understands (e.g.
        ``"2026-01-01 10:00:00"``), is taken as a date and time.
        """
        if isinstance(t_breach, (int, float, np.integer, np.floating)):
            return float(t_breach)
        if isinstance(t_breach, (str, datetime, np.datetime64)):
            tref = self.model.config.get("tref")
            if tref is None:
                raise ValueError(
                    "t_breach was given as a date and time but 'tref' is not set "
                    "in the model config. Set tref first, or give t_breach in "
                    "seconds."
                )
            return (pd.Timestamp(t_breach) - pd.Timestamp(tref)).total_seconds()
        raise TypeError(
            "t_breach must be a number (seconds since tref), a datetime or a "
            f"date-time string, got {type(t_breach)}."
        )


def _name(row: pd.Series, i: int) -> str:
    """Name of a dike breach (SFINCS requires one), by default its number."""
    name = row.get("name", "")
    name = name.strip() if isinstance(name, str) else ""
    return name or f"breach_{i + 1:03d}"


def _is_missing(value) -> bool:
    """True for None, NaN, pd.NA and pd.NaT."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    return isinstance(value, (float, np.floating)) and bool(np.isnan(value))


def _clean_rules(rules, label) -> list[dict]:
    """Rules as an ordered list of ``{"operation", "when"}`` dicts.

    ``None`` (or NaN, in a column) means no rules. Raises a ValueError for
    anything else that is not a list of dicts, and for a rule with an unknown
    operation or without a condition.
    """
    if _is_missing(rules):
        return []
    if not isinstance(rules, (list, tuple)):
        raise ValueError(
            f"The rules of dike breach {label!r} must be a list of "
            f"{{'operation', 'when'}} dicts, got {rules!r}."
        )
    cleaned = []
    for j, rule in enumerate(rules):
        if not isinstance(rule, Mapping):
            raise ValueError(
                f"Rule {j + 1} of dike breach {label!r} is not valid: it must be "
                f"an {{'operation', 'when'}} dict, got {rule!r}."
            )
        operation = str(rule.get("operation", "")).lower().strip()
        when = str(rule.get("when", "") or "").strip()
        if operation not in _RULE_OPERATIONS or not when:
            raise ValueError(
                f"Rule {j + 1} of dike breach {label!r} is not valid: it needs an "
                f"'operation' ({', '.join(_RULE_OPERATIONS)}) and a 'when' "
                f"expression, got {dict(rule)!r}."
            )
        cleaned.append({"operation": operation, "when": when})
    return cleaned


def _validate(gdf: gpd.GeoDataFrame) -> None:
    """Check the breach parameters; raises a ValueError for the first problem."""
    for i, (_, row) in enumerate(gdf.iterrows()):
        label = f"Dike breach {_name(row, i)!r}"
        values = {}
        for col in _REQUIRED + ("t_breach", "submergence_ratio"):
            try:
                values[col] = float(row[col])
            except (TypeError, ValueError):
                values[col] = np.nan
            if not np.isfinite(values[col]):
                raise ValueError(f"{label}: {col} must be a number, got {row[col]!r}.")
        # An observation point is x and y, or neither
        for obs in ("obs_1", "obs_2"):
            xy = []
            for col in (f"{obs}_x", f"{obs}_y"):
                try:
                    xy.append(float(row[col]))
                except (TypeError, ValueError):
                    raise ValueError(
                        f"{label}: {col} must be a number, got {row[col]!r}."
                    ) from None
            if np.isnan(xy[0]) != np.isnan(xy[1]):
                raise ValueError(f"{label}: only one of {obs}_x and {obs}_y is given.")
        if values["z_min"] > values["z_crest"]:
            raise ValueError(
                f"{label}: z_min ({values['z_min']}) must not be higher than z_crest "
                f"({values['z_crest']})."
            )
        if values["B0"] <= 0.0:
            raise ValueError(f"{label}: B0 must be larger than 0, got {values['B0']}.")
        # SFINCS only gives the breach its width B0 in phase 1, so without a
        # phase 1 the breach would start at zero width
        if values["t0"] <= 0.0:
            raise ValueError(f"{label}: t0 must be larger than 0, got {values['t0']}.")
        if not 0.0 < values["submergence_ratio"] <= 1.0:
            raise ValueError(
                f"{label}: submergence_ratio must be larger than 0 and at most 1, "
                f"got {values['submergence_ratio']}."
            )
        core = row["dike_core"]
        if (
            isinstance(core, (bool, np.bool_))
            or not isinstance(core, (int, float, np.integer, np.floating))
            or core not in _DIKE_CORES
        ):
            raise ValueError(
                f"{label}: dike_core must be 1 (sand) or 2 (clay), "
                f"got {row['dike_core']!r}."
            )
