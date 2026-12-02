import logging
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr
import xugrid as xu

from hydromt import hydromt_step
from hydromt.model.components import ModelComponent

from hydromt_sfincs.workflows.merge import merge_multi_dataarrays
from hydromt_sfincs.components.quadtree import SfincsQuadtreeMixin

if TYPE_CHECKING:
    from hydromt_sfincs import SfincsModel

logger = logging.getLogger(f"hydromt.{__name__}")

# Short dataset keys in fw_list / fwig_list, and the variables SFINCS reads
# from snapwave_fwfile (see SFINCS keyword snapwave_fwfile).
_VARIABLES = {"fw": "snapwave_fw", "fwig": "snapwave_fwig"}

_ATTRS = {
    "snapwave_fw": {
        "standard_name": "SnapWave bottom friction factor incident waves",
        "unit": "-",
    },
    "snapwave_fwig": {
        "standard_name": "SnapWave bottom friction factor infragravity waves",
        "unit": "-",
    },
}


class SnapWaveQuadtreeRoughness(SfincsQuadtreeMixin, ModelComponent):
    """SnapWave spatially varying bottom friction component for quadtree grids.

    Writes the friction factors for incident (``snapwave_fw``) and infragravity
    (``snapwave_fwig``) waves per quadtree cell to ``snapwave_fwfile``. When this
    file is given, SFINCS uses it instead of the uniform ``snapwave_fw`` and
    ``snapwave_fwig`` and their ``snapwave_fw(ig)_ratio`` above ``rgh_lev_land``.
    """

    def __init__(
        self,
        model: "SfincsModel",
    ):
        # The data is stored in model.quadtree_grid.data["snapwave_fw(ig)"]
        super().__init__(
            model=model,
        )

    @property
    def data(self):
        """Return only SnapWave friction layers, retaining the parent mesh."""
        data = self.model.quadtree_grid.data
        return data[[name for name in self.grid_variables if name in data]]

    @property
    def mask(self):
        """Get the SnapWave mask from the quadtree grid (None if not set)."""
        return self.model.quadtree_snapwave_mask.data.get("snapwave_mask")

    grid_variables = ("snapwave_fw", "snapwave_fwig")

    def read(self):
        """Read the SnapWave friction layers from their own file."""
        # the grid defines the mesh these layers live on, so load it first
        if self.model.quadtree_grid._data is None:
            self.model.quadtree_grid.read(read_components=False)
        filename = self.model.config.get("snapwave_fwfile", abs_path=True)
        if filename is None or not filename.is_file():
            return
        self.model.quadtree_grid._read_layers(filename)

    def write(self):
        """Write the SnapWave friction layers to their own file."""
        self.model.quadtree_grid._write_layers(
            list(self.grid_variables), "snapwave_fwfile", "snapwave_fw.nc"
        )

    @hydromt_step
    def create(
        self,
        fw_list: list[dict] | None = None,
        fwig_list: list[dict] | None = None,
        fw_sea: float | None = None,
        fw_land: float | None = None,
        fwig_sea: float | None = None,
        fwig_land: float | None = None,
        rgh_lev_land: float | None = None,
        nrmax: int = 2000,
    ):
        """Interpolate SnapWave bottom friction factors to the quadtree grid.

        Adds model grid layers (written to ``snapwave_fwfile``):

        * **snapwave_fw**: friction factor for incident waves [-]
        * **snapwave_fwig**: friction factor for infragravity waves [-]

        Cells without data from ``fw_list`` / ``fwig_list`` are filled with constant
        sea and land values, distinguished by ``rgh_lev_land``. By default these
        reproduce the uniform SnapWave friction of the model config: ``snapwave_fw``
        below and ``snapwave_fw * snapwave_fw_ratio`` above ``rgh_lev_land`` (same
        for fwig), so a run without any datasets gives the same result as without
        the file.

        Parameters
        ----------
        fw_list, fwig_list : list[dict], optional
            Lists of dictionaries with friction factor datasets for incident and
            infragravity waves. Each dictionary should contain one of the following:

            * (1) fw (for fw_list) or fwig (for fwig_list): filename (or Path) of
              gridded data with friction factors
            * (2) lulc and reclass_table: a combination of a filename of gridded
              landuse/landcover and a mapping table with a column ``fw`` (fw_list)
              or ``fwig`` (fwig_list)

            In addition, optional merge arguments can be provided, e.g.: merge_method,
            reproj_method, mask (polygons of the valid area of the dataset).
        fw_sea, fw_land : float, optional
            Constant friction factors for incident waves below and above
            ``rgh_lev_land``, used to fill cells without data. By default
            ``snapwave_fw`` and ``snapwave_fw * snapwave_fw_ratio`` from the config.
        fwig_sea, fwig_land : float, optional
            As fw_sea and fw_land, for infragravity waves. By default
            ``snapwave_fwig`` and ``snapwave_fwig * snapwave_fwig_ratio``.
        rgh_lev_land : float, optional
            Elevation level above which the land values are used, by default
            ``rgh_lev_land`` from the config, or 0.0. As in SnapWave, cells with an
            elevation equal to rgh_lev_land get the sea value.
        nrmax : int, optional
            Maximum number of points to interpolate in a single chunk, by default 2000.
        """
        config = self.model.config
        if rgh_lev_land is None:
            rgh_lev_land = config.get("rgh_lev_land", fallback=0.0)
        if fw_sea is None:
            fw_sea = config.get("snapwave_fw")
        if fw_land is None:
            fw_land = fw_sea * config.get("snapwave_fw_ratio")
        if fwig_sea is None:
            fwig_sea = config.get("snapwave_fwig")
        if fwig_land is None:
            fwig_land = fwig_sea * config.get("snapwave_fwig_ratio")

        inputs = {
            "fw": (fw_list, fw_sea, fw_land),
            "fwig": (fwig_list, fwig_sea, fwig_land),
        }
        grid = self.model.quadtree_grid.data.grid
        for key, (datasets, value_sea, value_land) in inputs.items():
            values = self._interpolate(key, datasets or [], nrmax=nrmax)
            values = self._fill_constant(values, value_sea, value_land, rgh_lev_land)

            # Convert to ugrid-dataarray and set in parent grid
            name = _VARIABLES[key]
            da = xr.DataArray(
                values.astype(np.float32),
                dims=[grid.face_dimension],
                attrs=_ATTRS[name],
            )
            self.model.quadtree_grid.set(xu.UgridDataArray(da, grid), name=name)

        # Set netcdf friction file to config
        self.model.config.set("snapwave_fwfile", "snapwave_fw.nc")

    def _interpolate(self, key: str, datasets: list[dict], nrmax: int) -> np.ndarray:
        """Interpolate the datasets of one variable to all quadtree cells (nan if no data)."""
        values = np.full(self.model.quadtree_grid.data.grid.n_face, np.nan)
        if len(datasets) == 0:
            return values

        da_list = self._parse_fw_list(datasets, key)

        # Define the function to compute friction for a chunk of the quadtree grid
        def compute_friction(da_like, ilev=None):
            return merge_multi_dataarrays(
                da_list=da_list,
                da_like=da_like,
                interp_method="linear",
                logger=logger,
            )

        # Apply the friction computation in chunks over the quadtree grid
        self.compute_quadtree(compute_friction, values, nrmax=nrmax)
        return values

    def _fill_constant(
        self,
        values: np.ndarray,
        value_sea: float,
        value_land: float,
        rgh_lev_land: float,
    ) -> np.ndarray:
        """Fill nan cells with the sea or land value, based on elevation."""
        nr_nan = int(np.isnan(values).sum())
        if nr_nan == 0:
            return values
        if "z" in self.model.quadtree_grid.data:
            logger.info(
                f"Filled {nr_nan} remaining cells with depth-based friction "
                f"({value_sea} below, {value_land} above {rgh_lev_land} m)."
            )
            z = self.model.quadtree_grid.data["z"].values
            values0 = np.where(z > rgh_lev_land, value_land, value_sea)
        else:
            logger.info(
                f"Filled {nr_nan} remaining cells with the sea friction {value_sea}, "
                f"since no elevation information is available."
            )
            values0 = np.full(values.shape, value_sea)
        return np.where(np.isnan(values), values0, values)

    def _parse_fw_list(self, datasets: list[dict], key: str) -> list[dict]:
        """Parse a list of friction datasets into xr.DataArrays and gdf.GeoDataFrames.

        * ``key`` ("fw" or "fwig") or "da" is parsed into da (xr.DataArray)
        * "lulc" is parsed into da using the column ``key`` of "reclass_table"
        * "mask" is parsed into gdf_valid (gpd.GeoDataFrame)
        """
        copy_keys = ["reproj_method", "merge_method"]

        datasets_out = []
        for dataset in datasets:
            dd = {}
            if key in dataset or "da" in dataset:
                da = self.data_catalog.get_rasterdataset(
                    dataset.get(key, dataset.get("da")),
                    bbox=self.model.bbox,
                    buffer=10,
                )
            elif "lulc" in dataset:
                # landuse/landcover should always be combined with a mapping table
                reclass_table = dataset.get("reclass_table")
                if reclass_table is None:
                    raise IOError(
                        f"SnapWave friction 'reclass_table' csv file with a '{key}' "
                        "column must be provided together with 'lulc'."
                    )
                da_lulc = self.data_catalog.get_rasterdataset(
                    dataset["lulc"],
                    bbox=self.model.bbox,
                    buffer=10,
                    variables=["lulc"],
                )
                df_map = self.data_catalog.get_dataframe(
                    reclass_table,
                    source_kwargs={
                        "driver": {"name": "pandas", "options": {"index_col": 0}}
                    },
                )
                if key not in df_map.columns:
                    raise ValueError(
                        f"SnapWave friction reclass_table has no '{key}' column."
                    )
                da = da_lulc.raster.reclassify(df_map[[key]])[key]
            else:
                raise ValueError(
                    f"No '{key}' or 'lulc' dataset provided in SnapWave {key}_list."
                )
            dd.update({"da": da})

            # read geodataframes describing valid areas
            if "mask" in dataset:
                gdf_valid = self.data_catalog.get_geodataframe(
                    dataset["mask"],
                    bbox=self.model.bbox,
                )
                dd.update({"gdf_valid": gdf_valid})

            # copy remaining merge arguments
            for k in copy_keys:
                if k in dataset:
                    dd[k] = dataset[k]
            datasets_out.append(dd)

        return datasets_out
