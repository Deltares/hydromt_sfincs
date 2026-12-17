"""Urban-drainage-area component for SFINCS.

Wraps the ``urbfile`` input described in
``SFINCS/docs/input_urban_drainage.rst``. Each row in the component's
GeoDataFrame is one drainage zone; the zone geometry is a Polygon, and
the scalar properties (name, type, outfall, design_precip, ...) are
stored as regular columns. On disk the zones are serialised to a TOML
``sfincs.urb`` file plus one or more Delft3D-style ``.pol`` polygon
files (zones that share a ``polygon_file`` are written together in the
same polygon file).

Two zone ``type``s are currently supported:

* ``piped_drainage``
* ``injection_well``

Both use the same set of columns, but only the keys relevant to each
zone's type are serialised to the TOML file.
"""

from __future__ import annotations

import logging
import re
from os.path import join
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import tomli_w
import tomllib
from shapely.geometry import Polygon

from hydromt import hydromt_step
from hydromt.model.components import ModelComponent

from hydromt_sfincs import readers, writers

if TYPE_CHECKING:
    from hydromt_sfincs.sfincs import SfincsModel


logger = logging.getLogger(f"hydromt.{__name__}")


_VALID_TYPES = ("piped_drainage", "injection_well")


# Fill value for every non-core column. :meth:`set` applies these to every
# row *after* validation, so that the GeoDataFrame always carries the full
# schema regardless of which zone types are present. They only fill the
# columns a row did not need: the fields SFINCS requires for a zone's own
# type (``design_precip`` or ``max_outfall_rate`` and, with an outfall,
# ``outfall_x`` / ``outfall_y`` for piped drainage; ``injection_rate`` and
# ``maximum_capacity`` for injection wells) must be given and are checked
# before the fill.
_DEFAULTS: dict = {
    "h_threshold": 0.0,
    "outfall_x": 0.0,
    "outfall_y": 0.0,
    "design_precip": np.nan,
    "max_outfall_rate": np.nan,
    "dh_design_min": 0.1,
    "include_outfall": True,
    "check_valve": False,
    "injection_rate": 0.2,
    "maximum_capacity": 1000.0,
}

# Polygon file for zones that do not name one themselves
_DEFAULT_POLYGON_FILE = "sfincs.pol"

_TRUE_STRINGS = ("true", "t", "yes", "y", "1")
_FALSE_STRINGS = ("false", "f", "no", "n", "0")


def _to_bool(value, default: bool, column: str) -> bool:
    """Convert a boolean setting to ``bool``, and refuse what is not a boolean.

    ``bool("False")`` is ``True``, so text values (as found in vector files)
    are read by their meaning. Missing values get the default.
    """
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return default
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "":
            return default
        if text in _TRUE_STRINGS:
            return True
        if text in _FALSE_STRINGS:
            return False
    elif isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return bool(value)
    raise ValueError(
        f"Invalid value {value!r} for '{column}': expected a boolean "
        "(True/False, 1/0, 'true'/'false', 'yes'/'no')."
    )


class SfincsUrbanDrainageAreas(ModelComponent):
    """SFINCS urban-drainage-area component.

    Stores one row per drainage zone as a polygon with scalar attribute
    columns. Reads and writes the ``sfincs.urb`` TOML file and its
    associated ``.pol`` polygon files.
    """

    def __init__(
        self,
        model: "SfincsModel",
    ):
        self._filename: str = "sfincs.urb"
        self._data: Optional[gpd.GeoDataFrame] = None
        super().__init__(
            model=model,
        )

    # ----- data access -------------------------------------------------

    @property
    def data(self) -> gpd.GeoDataFrame:
        """Urban drainage areas as a GeoDataFrame (one polygon per row)."""
        if self._data is None:
            self._initialize()
        return self._data

    @property
    def gdf(self) -> gpd.GeoDataFrame:
        """Alias of :attr:`data`."""
        return self.data

    @property
    def nr_areas(self) -> int:
        # Go through self.data (not self._data) so a saved urb file is
        # lazily read on first access in reading mode.
        if self.data is None or self.data.empty:
            return 0
        return len(self.data.index)

    @property
    def list_names(self) -> List[str]:
        if self.data is None or self.data.empty:
            return []
        return list(self.data["name"].astype(str).values)

    def _initialize(self, skip_read: bool = False) -> None:
        if self._data is None:
            self._data = gpd.GeoDataFrame()
            # read() returns right away when there is no urbfile in the config
            if self.root.is_reading_mode() and not skip_read:
                self.read()

    # ----- read / write ------------------------------------------------

    def read(self, filename: Union[str, Path] = None) -> None:
        """Read a SFINCS ``*.urb`` TOML file and its referenced ``.pol`` polygons.

        The filename is taken from ``urbfile`` in the model config if not
        explicitly given.
        """
        self.root._assert_read_mode()

        abs_file_path = self.model.config.get_set_file_variable(
            "urbfile", value=filename
        )
        if abs_file_path is None:
            return
        if not abs_file_path.exists():
            raise FileNotFoundError(
                f"Urban drainage areas file not found: {abs_file_path}"
            )

        with open(abs_file_path, "rb") as f:
            doc = tomllib.load(f)

        zones = doc.get("urban_drainage_zone", [])
        if not zones:
            self._data = gpd.GeoDataFrame()
            return

        urb_root = abs_file_path.parent
        # Cache polygons per polygon_file so multiple zones sharing a file
        # only trigger one read.
        poly_cache: Dict[Path, Dict[str, np.ndarray]] = {}

        rows: List[dict] = []
        geoms: List = []
        for i, z in enumerate(zones):
            name = z.get("name")
            ztype = z.get("type")
            polygon_file = z.get("polygon_file")
            if not name or not ztype or not polygon_file:
                raise ValueError(
                    f"Zone {i} in {abs_file_path} is missing a required key "
                    f"('name', 'type', 'polygon_file')"
                )
            if ztype not in _VALID_TYPES:
                raise ValueError(
                    f"Zone '{name}' has unsupported type {ztype!r}; "
                    f"expected one of {_VALID_TYPES}"
                )

            poly_path = (urb_root / polygon_file).resolve()
            if poly_path not in poly_cache:
                feats = readers.read_geoms(poly_path)
                poly_cache[poly_path] = {
                    str(f["name"]): np.column_stack([f["x"], f["y"]]) for f in feats
                }
            polys = poly_cache[poly_path]
            if name not in polys:
                raise KeyError(
                    f"Zone '{name}' not found in polygon file {polygon_file}"
                )

            geoms.append(Polygon(polys[name]))
            row = dict(z)
            # TOML stores piped outfall as a 2-element ``outfall = [x, y]``
            # array; the gdf keeps the split ``outfall_x`` / ``outfall_y``
            # columns so the rest of the code can index into them directly.
            outfall = row.pop("outfall", None)
            if outfall is not None:
                row["outfall_x"] = float(outfall[0])
                row["outfall_y"] = float(outfall[1])
            rows.append(row)

        gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=self.model.crs)
        self.set(gdf, merge=False)

    def write(self, filename: Union[str, Path] = None) -> None:
        """Write the ``sfincs.urb`` TOML file and its ``.pol`` polygon files."""
        self.root._assert_write_mode()

        # self.data (not self._data), so that the areas of an existing model
        # are read first
        if self.data.empty:
            logger.debug("No urban drainage areas available to write.")
            return

        abs_file_path = self.model.config.get_set_file_variable(
            key="urbfile", value=filename, default=self._filename
        )
        abs_file_path.parent.mkdir(parents=True, exist_ok=True)

        # Group polygons by their target .pol file so a single file holds
        # every zone that shares the same ``polygon_file`` value.
        poly_groups: Dict[Path, List[dict]] = {}
        zone_tables: List[dict] = []
        for _, row in self.data.iterrows():
            polygon_file = row["polygon_file"]
            poly_path = (abs_file_path.parent / polygon_file).resolve()
            coords = np.asarray(row.geometry.exterior.coords, dtype=float)
            feat = {
                "name": str(row["name"]),
                "x": list(coords[:, 0]),
                "y": list(coords[:, 1]),
            }
            poly_groups.setdefault(poly_path, []).append(feat)
            zone_tables.append(_row_to_toml_table(row))

        fmt = (
            "%.6f"
            if self.model.crs is not None and self.model.crs.is_geographic
            else "%.1f"
        )
        for poly_path, feats in poly_groups.items():
            poly_path.parent.mkdir(parents=True, exist_ok=True)
            writers.write_geoms(poly_path, feats, stype="pol", fmt=fmt)

        # tomli_w always wraps arrays across multiple lines. Collapse
        # the two-element ``outfall`` array back onto one line for
        # readability — done as a post-process text substitution since
        # the library has no inline-array option.
        doc = tomli_w.dumps({"urban_drainage_zone": zone_tables})
        doc = re.sub(
            r"outfall = \[\s*([^,\]]+?)\s*,\s*([^,\]]+?)\s*,?\s*\]",
            r"outfall = [\1, \2]",
            doc,
        )
        with open(abs_file_path, "w") as f:
            f.write(doc)

        if self.model.write_gis:
            writers.write_vector(
                self.data,
                name="urb",
                root=join(self.model.root.path, "gis"),
            )

    # ----- set / create / delete / clear -------------------------------

    def set(self, gdf: gpd.GeoDataFrame, merge: bool = True) -> None:
        """Set the component's GeoDataFrame, optionally merging with existing rows.

        Parameters
        ----------
        gdf
            GeoDataFrame of Polygon geometries (reprojected to the model CRS
            if needed), with at minimum the columns ``name`` and ``type``,
            plus the fields relevant to the zone's type. ``outfall_x`` and
            ``outfall_y`` are in the model CRS; they are not reprojected.
            ``polygon_file`` is optional: zones without one go to the
            polygon file of the existing zones, or to ``sfincs.pol``.
        merge
            When ``True`` (default), append to existing rows; otherwise
            replace.
        """
        gdf = gdf.copy()
        if not gdf.geometry.type.isin(["Polygon"]).all():
            raise ValueError("Urban drainage areas must be Polygon geometries.")
        # The .pol file holds one ring per zone, so a hole cannot be stored
        with_holes = gdf.geometry.apply(lambda g: len(g.interiors) > 0)
        if with_holes.any():
            names = (
                gdf.loc[with_holes, "name"].astype(str).tolist()
                if "name" in gdf.columns
                else list(gdf.index[with_holes])
            )
            raise ValueError(
                f"Urban drainage areas cannot have holes (interior rings): {names}"
            )
        if gdf.crs is None:
            raise ValueError("Input GeoDataFrame must have a CRS set.")
        if self.model.crs is not None and gdf.crs != self.model.crs:
            gdf = gdf.to_crs(self.model.crs)

        missing = [c for c in ("name", "type") if c not in gdf.columns]
        if missing:
            raise ValueError(f"Required column(s) missing from gdf: {missing}")

        # Booleans first: the checks below use include_outfall
        for col, default in _DEFAULTS.items():
            if isinstance(default, bool) and col in gdf.columns:
                gdf[col] = [_to_bool(v, default, col) for v in gdf[col]]

        # The name as it is written to the files and read back: a string
        # without leading or trailing blanks. Normalise before the checks, so
        # that 1 and "1", or "a" and " a ", count as the same name.
        no_name = gdf["name"].isna() | (gdf["name"].astype(str).str.strip() == "")
        if no_name.any():
            raise ValueError(
                "Urban drainage areas need a name; missing or blank in row(s): "
                f"{list(gdf.index[no_name])}"
            )
        gdf["name"] = gdf["name"].astype(str).str.strip()

        if gdf["name"].duplicated().any():
            dups = gdf.loc[gdf["name"].duplicated(), "name"].tolist()
            raise ValueError(f"Duplicate zone name(s): {dups}")

        bad_types = ~gdf["type"].isin(_VALID_TYPES)
        if bad_types.any():
            raise ValueError(
                f"Invalid type(s): {gdf.loc[bad_types, 'type'].unique().tolist()}; "
                f"expected one of {_VALID_TYPES}"
            )

        for _, row in gdf.iterrows():
            if row["type"] == "piped_drainage":
                has_precip = pd.notna(row.get("design_precip"))
                has_rate = pd.notna(row.get("max_outfall_rate"))
                if has_precip and has_rate:
                    raise ValueError(
                        f"Zone {row['name']!r}: specify only one of "
                        "'design_precip' or 'max_outfall_rate'"
                    )
                if not (has_precip or has_rate):
                    raise ValueError(
                        f"Zone {row['name']!r}: piped_drainage needs "
                        "'design_precip' or 'max_outfall_rate'"
                    )
                include_outfall = row.get(
                    "include_outfall", _DEFAULTS["include_outfall"]
                )
                if include_outfall and not (
                    pd.notna(row.get("outfall_x")) and pd.notna(row.get("outfall_y"))
                ):
                    raise ValueError(
                        f"Zone {row['name']!r}: piped_drainage needs 'outfall_x' "
                        "and 'outfall_y' (or set 'include_outfall' to False)"
                    )
            elif row["type"] == "injection_well":
                if not pd.notna(row.get("injection_rate")):
                    raise ValueError(
                        f"Zone {row['name']!r}: injection_well needs 'injection_rate'"
                    )
                if not pd.notna(row.get("maximum_capacity")):
                    raise ValueError(
                        f"Zone {row['name']!r}: injection_well needs 'maximum_capacity'"
                    )

        # Keep the zones that overlap the model region. A zone is an area: it
        # may reach beyond the active cells (over land that was cut from the
        # grid, or past the edge), SFINCS uses the cells that are inside it.
        region = self.model.region
        if region is not None and not region.empty:
            within = gdf.intersects(region.union_all())
            if within.any() == False:  # noqa: E712
                raise ValueError(
                    "None of the urban drainage areas overlap the model domain."
                )
            if not within.all():
                logger.info(
                    "Dropping %d urban drainage area(s) that fall outside the model domain: %s",
                    int((~within).sum()),
                    list(gdf.loc[~within, "name"].astype(str).values),
                )
                gdf = gdf.loc[within].reset_index(drop=True)

        # self.data (not self._data), so that the areas of an existing model
        # are read before new ones are added to them
        existing_data = self.data if merge else None
        has_existing = existing_data is not None and not existing_data.empty

        # Zones without a polygon file go to the file of the existing zones
        polygon_file = (
            str(existing_data["polygon_file"].iloc[0])
            if has_existing
            else _DEFAULT_POLYGON_FILE
        )
        if "polygon_file" not in gdf.columns:
            gdf["polygon_file"] = polygon_file
        else:
            no_file = gdf["polygon_file"].isna() | (
                gdf["polygon_file"].astype(str).str.strip() == ""
            )
            gdf.loc[no_file, "polygon_file"] = polygon_file

        if has_existing:
            existing = set(existing_data["name"].astype(str))
            dups = [n for n in gdf["name"].astype(str) if n in existing]
            if dups:
                raise ValueError(
                    f"Zone name(s) already in use: {dups}. Zone names must be "
                    "unique: SFINCS matches each zone to its polygon by name."
                )
            gdf = gpd.GeoDataFrame(
                pd.concat([existing_data, gdf], ignore_index=True),
                crs=self.model.crs,
            )
            logger.info("Adding new urban drainage areas to existing ones.")

        gdf = gdf.reset_index(drop=True)

        # Ensure every non-core column exists with its default and fill
        # any missing values. After this, every row carries the full
        # column set regardless of its zone type — columns that are
        # irrelevant for a given row still hold their default. Boolean
        # columns go through _to_bool so they land as bool dtype (after a
        # merge they can hold missing values again).
        for col, default in _DEFAULTS.items():
            if col not in gdf.columns:
                gdf[col] = default
            elif isinstance(default, bool):
                gdf[col] = np.array(
                    [_to_bool(v, default, col) for v in gdf[col]], dtype=bool
                )
            else:
                gdf[col] = gdf[col].fillna(default)

        self._data = gdf

    @hydromt_step
    def create(
        self,
        locations: Union[str, Path, gpd.GeoDataFrame],
        merge: bool = True,
        **kwargs,
    ) -> None:
        """Create urban drainage areas of mixed types from a polygon source.

        The input must carry a ``type`` column for every row (one of
        ``"piped_drainage"`` or ``"injection_well"``) plus the settings the
        zone needs as columns (see :meth:`create_piped_drainage` and
        :meth:`create_injection_well`, which take the settings as arguments
        and need no ``type`` column).

        Zones without a ``name`` get one (``urb_0001``, ...; names in use are
        skipped). ``urbfile`` is set in the model config if it is not set
        yet. An optional ``polygon_file`` column says in which ``.pol`` file
        a zone's polygon is written; without it the polygon file of the
        existing zones is used, or ``sfincs.pol``.

        Parameters
        ----------
        locations
            Path, data-catalog source name, or GeoDataFrame of polygons.
        merge
            If ``True`` (default), append to existing areas; otherwise
            replace them.
        **kwargs
            Passed to ``data_catalog.get_geodataframe``.
        """
        self._create(locations, zone_type=None, settings={}, merge=merge, **kwargs)

    @hydromt_step
    def create_piped_drainage(
        self,
        locations: Union[str, Path, gpd.GeoDataFrame],
        outfall: Optional[Tuple[float, float]] = None,
        design_precip: Optional[float] = None,
        max_outfall_rate: Optional[float] = None,
        dh_design_min: Optional[float] = None,
        include_outfall: Optional[bool] = None,
        check_valve: Optional[bool] = None,
        h_threshold: Optional[float] = None,
        merge: bool = True,
        **kwargs,
    ) -> None:
        """Create piped drainage areas from polygons.

        Every polygon in ``locations`` becomes a zone of type
        ``piped_drainage`` with the settings given here. A setting can also
        be given per area, as a column of ``locations`` with the same name
        (``outfall_x`` and ``outfall_y`` for the outfall): a value in a
        column takes precedence over the argument. Settings that are given
        neither way get the SFINCS default.

        A zone needs either ``design_precip`` or ``max_outfall_rate`` (not
        both) and, unless ``include_outfall`` is ``False``, an outfall.

        Parameters
        ----------
        locations
            Path, data-catalog source name, or GeoDataFrame of polygons.
        outfall
            ``(x, y)`` of the outfall, in the model CRS.
        design_precip
            Design precipitation rate of the drainage system (mm/hr).
        max_outfall_rate
            Maximum discharge at the outfall (m3/s), instead of
            ``design_precip``.
        dh_design_min
            Minimum design head (m). SFINCS default: 0.1.
        include_outfall
            Whether the drained water is released at the outfall. SFINCS
            default: ``True``.
        check_valve
            Whether a check valve prevents backflow from the outfall. SFINCS
            default: ``False``.
        h_threshold
            Depth (m) over which the drainage rate ramps up from zero to its
            maximum. SFINCS default: 0.0.
        merge
            If ``True`` (default), append to existing areas; otherwise
            replace them.
        **kwargs
            Passed to ``data_catalog.get_geodataframe``.

        See Also
        --------
        create_injection_well, create
        """
        settings = {
            "outfall_x": None if outfall is None else float(outfall[0]),
            "outfall_y": None if outfall is None else float(outfall[1]),
            "design_precip": design_precip,
            "max_outfall_rate": max_outfall_rate,
            "dh_design_min": dh_design_min,
            "include_outfall": include_outfall,
            "check_valve": check_valve,
            "h_threshold": h_threshold,
        }
        self._create(
            locations,
            zone_type="piped_drainage",
            settings=settings,
            merge=merge,
            **kwargs,
        )

    @hydromt_step
    def create_injection_well(
        self,
        locations: Union[str, Path, gpd.GeoDataFrame],
        injection_rate: Optional[float] = None,
        maximum_capacity: Optional[float] = None,
        h_threshold: Optional[float] = None,
        merge: bool = True,
        **kwargs,
    ) -> None:
        """Create injection well areas from polygons.

        Every polygon in ``locations`` becomes a zone of type
        ``injection_well`` with the settings given here. A setting can also
        be given per area, as a column of ``locations`` with the same name:
        a value in a column takes precedence over the argument.

        A zone needs both ``injection_rate`` and ``maximum_capacity``.

        Parameters
        ----------
        locations
            Path, data-catalog source name, or GeoDataFrame of polygons.
        injection_rate
            Total pump rate of the zone (m3/s).
        maximum_capacity
            Total storage capacity of the wells (m3).
        h_threshold
            Depth (m) over which the drainage rate ramps up from zero to its
            maximum. SFINCS default: 0.0.
        merge
            If ``True`` (default), append to existing areas; otherwise
            replace them.
        **kwargs
            Passed to ``data_catalog.get_geodataframe``.

        See Also
        --------
        create_piped_drainage, create
        """
        settings = {
            "injection_rate": injection_rate,
            "maximum_capacity": maximum_capacity,
            "h_threshold": h_threshold,
        }
        self._create(
            locations,
            zone_type="injection_well",
            settings=settings,
            merge=merge,
            **kwargs,
        )

    def _create(
        self,
        locations: Union[str, Path, gpd.GeoDataFrame],
        zone_type: Optional[str],
        settings: dict,
        merge: bool,
        **kwargs,
    ) -> None:
        """Shared part of the create methods.

        ``zone_type`` is the type for all polygons, or ``None`` when the
        source has a ``type`` column. ``settings`` holds the values for the
        whole call; a value in a column of the source takes precedence.
        """
        gdf = (
            self.data_catalog.get_geodataframe(
                locations, geom=self.model.region, **kwargs
            )
            .to_crs(self.model.crs)
            .copy()
        )

        if zone_type is None:
            if "type" not in gdf.columns:
                raise ValueError(
                    "Input GeoDataFrame must have a 'type' column with values "
                    f"from {_VALID_TYPES}. Without one, use "
                    "create_piped_drainage or create_injection_well."
                )
        elif "type" not in gdf.columns:
            gdf["type"] = zone_type
        else:
            gdf["type"] = gdf["type"].fillna(zone_type)
            other = gdf["type"] != zone_type
            if other.any():
                raise ValueError(
                    f"The 'type' column has other types than {zone_type!r}: "
                    f"{gdf.loc[other, 'type'].unique().tolist()}. Use create() "
                    "for a source with mixed types."
                )

        # A piped zone has either design_precip or max_outfall_rate. Do not
        # add the one given as argument to a row that has the other one.
        precip, rate = "design_precip", "max_outfall_rate"
        no_value = pd.Series(True, index=gdf.index)
        has_precip = gdf[precip].notna() if precip in gdf.columns else ~no_value
        has_rate = gdf[rate].notna() if rate in gdf.columns else ~no_value
        skip = {precip: has_rate, rate: has_precip}

        for col, value in settings.items():
            if value is None:
                continue
            if col not in gdf.columns:
                gdf[col] = None
            fill = gdf[col].isna()
            if col in skip:
                fill &= ~skip[col]
            if fill.all():
                gdf[col] = value
            else:
                gdf.loc[fill, col] = value

        # Names for the zones without one, skipping the names in use
        if "name" not in gdf.columns:
            gdf["name"] = None
        no_name = gdf["name"].isna() | (gdf["name"].astype(str).str.strip() == "")
        if no_name.any():
            used = set(gdf.loc[~no_name, "name"].astype(str))
            if merge:
                used |= set(self.list_names)
            names = []
            i = 0
            while len(names) < int(no_name.sum()):
                i += 1
                name = f"urb_{i:04d}"
                if name not in used:
                    names.append(name)
            gdf["name"] = gdf["name"].astype(object)
            gdf.loc[no_name, "name"] = names

        self.set(gdf, merge=merge)
        if self.model.config.get("urbfile") is None:
            self.model.config.set("urbfile", self._filename)

    def delete(self, index: Union[int, List[int]]) -> None:
        """Drop one or more urban drainage areas by row index."""
        if isinstance(index, int):
            index = [index]
        n = len(self.data)
        if not index or max(index) >= n or min(index) < 0:
            raise ValueError("One of the indices exceeds the index range.")
        self._data = self.data.drop(index).reset_index(drop=True)
        if self._data.empty:
            logger.warning("All urban drainage areas have been removed.")
            self.model.config.set("urbfile", None)

    def clear(self) -> None:
        """Empty the component and clear ``urbfile`` from the config."""
        self._data = gpd.GeoDataFrame()
        self.model.config.set("urbfile", None)


def _row_to_toml_table(row: pd.Series) -> dict:
    """Convert one GeoDataFrame row into its TOML-serialisable dict.

    ``set()`` guarantees every relevant column is populated, so only
    the per-type emission logic is applied here. ``design_precip`` and
    ``max_outfall_rate`` are XOR — whichever the user populated is
    emitted and the other is skipped.
    """
    out: dict = {
        "name": str(row["name"]),
        "type": str(row["type"]),
        "polygon_file": str(row["polygon_file"]),
        "h_threshold": float(row["h_threshold"]),
    }

    if row["type"] == "piped_drainage":
        # SFINCS needs the outfall only when the zone has one
        if bool(row["include_outfall"]):
            out["outfall"] = [float(row["outfall_x"]), float(row["outfall_y"])]
        if pd.notna(row["design_precip"]):
            out["design_precip"] = float(row["design_precip"])
        else:
            out["max_outfall_rate"] = float(row["max_outfall_rate"])
        out["dh_design_min"] = float(row["dh_design_min"])
        out["include_outfall"] = bool(row["include_outfall"])
        out["check_valve"] = bool(row["check_valve"])
    elif row["type"] == "injection_well":
        out["injection_rate"] = float(row["injection_rate"])
        out["maximum_capacity"] = float(row["maximum_capacity"])

    return out
