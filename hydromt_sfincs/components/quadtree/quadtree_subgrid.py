import logging
from pathlib import Path
from typing import TYPE_CHECKING, List

import xarray as xr

from hydromt.model.components import ModelComponent

from .subgrid_quadtree_builder import build_subgrid_table_quadtree

if TYPE_CHECKING:
    from hydromt_sfincs import SfincsModel

# TODO actually use the logger instead of print statements
logger = logging.getLogger(f"hydromt.{__name__}")


class SfincsQuadtreeSubgridTable(ModelComponent):
    def __init__(
        self,
        model: "SfincsModel",
    ):
        self._data: xr.Dataset = None
        super().__init__(
            model=model,
        )

    @property
    def data(self) -> xr.Dataset:
        """Model static gridded data as xarray.Dataset."""
        if self._data is None:
            self._initialize_grid()
        assert self._data is not None
        return self._data

    def _initialize_grid(self, skip_read: bool = False) -> None:
        """Initialize grid object."""
        if self._data is None:
            self._data = xr.Dataset()
            if self.root.is_reading_mode() and not skip_read:
                abs_file_path = self.model.config.get_set_file_variable(
                    "sbgfile",
                )
                if abs_file_path is None:
                    # File name not defined, so no subgrid in this model
                    return
                # if netcdf, read it with xarray
                self.read(filename=abs_file_path)

    def read(self, filename: str | Path = None):
        """Read SFINCS subgrid table (``*.nc``) file for quadtree grid.

        Parameters
        ----------
        filename : str or Path, optional
            File name to read, by default None (the ``sbgfile`` of the model
            configuration).
        """

        # First check whether this model uses a quadtree grid
        if not self.model.grid_type == "quadtree":
            logger.warning(
                "Quadtree subgrid table can only be used with quadtree grid. No subgrid table read."
            )
            return

        # Check that read mode is on
        self.root._assert_read_mode()

        # Get absolute file name and set it in config if crsfile is not None
        abs_file_path = self.model.config.get_set_file_variable(
            "sbgfile", value=filename
        )

        # Check if abs_file_path is None
        if abs_file_path is None:
            # File name not defined, so no subgrid in this model
            return

        # Check if thd file exists
        if not abs_file_path.exists():
            raise FileNotFoundError(f"Subgrid file not found: {abs_file_path}")

        # Read from netcdf file with xarray
        self._data = xr.load_dataset(abs_file_path)

    def write(self, filename: str | Path = None):
        """Write SFINCS subgrid table (``*.nc``) file for quadtree grid.

        Parameters
        ----------
        filename : str or Path, optional
            File name to write, by default None (the ``sbgfile`` of the model
            configuration, or ``sfincs_subgrid.nc`` if that is not set).
        """

        # Check that data is not empty
        if len(self.data.data_vars) == 0:
            logger.debug("No subgrid table available to write.")
            return

        # Set file name and get absolute path
        abs_file_path = self.model.config.get_set_file_variable(
            "sbgfile",
            value=filename,
            default="sfincs_subgrid.nc",
        )

        # Write XArray dataset to netcdf file
        abs_file_path.parent.mkdir(parents=True, exist_ok=True)
        self.data.to_netcdf(abs_file_path)

    def create(
        self,
        elevation_list,
        roughness_list: list = [],
        river_list: List[dict] = [],
        manning_land=0.04,
        manning_water=0.020,
        manning_level=1.0,
        nr_levels=10,
        nr_subgrid_pixels=20,
        nrmax=2000,
        max_gradient=999.0,
        depth_factor=1.0,
        huthresh=0.01,
        zmin=-999999.0,
        zmax=999999.0,
        write_dep_tif=True,
        write_man_tif=False,
        weight_option="min",
        buffer_cells=0,
        interp_method: str = "linear",
        quiet=False,
        progress_bar=None,
        slope_tables: bool = False,
    ):
        """Build SFINCS subgrid table for quadtree grid.

        Parameters
        ----------
        elevation_list : List[dict]
            List of dictionaries with topobathy data, see
            :py:meth:`~hydromt_sfincs.components.grid.subgrid.SfincsSubgridTable.create`.
        roughness_list : List[dict], optional
            List of dictionaries with Manning's n datasets, see
            :py:meth:`~hydromt_sfincs.components.grid.subgrid.SfincsSubgridTable.create`.
        river_list : List[dict], optional
            List of dictionaries with river datasets, see
            :py:meth:`~hydromt_sfincs.components.grid.subgrid.SfincsSubgridTable.create`.
        manning_land, manning_water : float, optional
            Constant Manning roughness values for land and water, by default 0.04
            and 0.02 s.m-1/3. Only used where no Manning's n dataset is provided,
            or to fill its nodata values.
        manning_level : float, optional
            Elevation level to distinguish land and water roughness, by default 1.0 m
        nr_levels : int, optional
            Number of levels to describe hypsometry, by default 10
        nr_subgrid_pixels : int, optional
            Number of subgrid pixels per computational cell, by default 20.
            Note that this value must be a multiple of 2.
        nrmax : int, optional
            Maximum number of cells per subgrid-block, by default 2000.
            These blocks are used to prevent memory issues while working with
            large datasets.
        max_gradient : float, optional
            If slope in hypsometry exceeds this value, then smoothing is applied,
            to prevent numerical stability problems, by default 999.0
        depth_factor : float, optional
            Factor by which the pixel elevations are multiplied, by default 1.0
        huthresh : float, optional
            Threshold depth in SFINCS model, by default 0.01 m
        zmin, zmax : float, optional
            Minimum and maximum elevation: pixel elevations are limited to this
            range, by default -999999.0 and 999999.0 m
        write_dep_tif, write_man_tif : bool, optional
            Write geotiff of the merged topobathy / roughness data on the subgrid
            resolution to the ``subgrid`` folder of the model, by default True
            and False
        weight_option : str, optional
            Weighting of the two halves (adjacent cells) of the u/v control volume
            in the conveyance at u/v points, by default "min":
            "min": conveyance of the half with the smallest flux q;
            "min-mean": blend from "min" to the whole u/v box, weighted by the wet
            fractions of both halves;
            "mean": average over the whole u/v box at every level, without
            distinguishing the halves. The conveyance depth is capped at the head
            over the face bed (the lowest pixel of the shallower half), so it
            starts at huthresh in the lowest level.
        buffer_cells : int, optional
            Number of cells between datasets to ensure smooth transition of bed
            levels, by default 0
        interp_method : str, optional
            Interpolation method used when merging the datasets, by default
            "linear"
        quiet : bool, optional
            Do not log progress messages, by default False
        progress_bar : object, optional
            Progress bar of a graphical user interface, updated per block,
            by default None
        slope_tables : bool, optional
            Also write the mean bed plane of each cell (z_zmean, z_dzbdx,
            z_dzbdy) and a volume-level table on the residual elevation
            (z_level_res, z_volmax_res), as used by slope-based flood mapping,
            by default False
        """

        highres_dir = None

        # get resolution and number of level
        res = self.model.quadtree_grid.data.attrs["dx"]
        nrlevels = self.model.quadtree_grid.data.attrs["nr_levels"]

        # convert to meters if geographic
        if self.model.crs.is_geographic:
            res = res * 111111.0
        # append parsed datasets per level
        elevation_list_per_level = []
        for ilev in range(nrlevels):
            # compute resolution per level
            res_level = res / (2**ilev)
            # convert to subgrid resolution for this level
            res_subgrid = res_level / nr_subgrid_pixels
            # parse datasets closest to subgrid resolution
            elevation_list_per_level.append(
                self.model._parse_elevation_list(elevation_list, res=res_subgrid)
            )
        elevation_list = elevation_list_per_level

        if len(roughness_list) > 0:
            # NOTE conversion from landuse/landcover to manning happens here
            roughness_list = self.model._parse_roughness_list(roughness_list)

        if len(river_list) > 0:
            river_list = self.model._parse_river_list(river_list)

        if write_dep_tif or write_man_tif:
            highres_dir = self.model.root.path / "subgrid"
            # check if directory exists using pathlib, otherwise create it
            if not highres_dir.exists():
                highres_dir.mkdir(parents=True, exist_ok=True)

        self._data = build_subgrid_table_quadtree(
            grid=self.model.quadtree_grid.data,
            elevation_list=elevation_list,
            roughness_list=roughness_list,
            river_list=river_list,
            manning_land=manning_land,
            manning_water=manning_water,
            manning_level=manning_level,
            nr_levels=nr_levels,
            nrmax=nrmax,
            nr_subgrid_pixels=nr_subgrid_pixels,
            max_gradient=max_gradient,
            depth_factor=depth_factor,
            huthresh=huthresh,
            zmin=zmin,
            zmax=zmax,
            highres_dir=highres_dir,
            write_dep_tif=write_dep_tif,
            write_man_tif=write_man_tif,
            weight_option=weight_option,
            slope_tables=slope_tables,
            buffer_cells=buffer_cells,
            interp_method=interp_method,
            quiet=quiet,
            progress_bar=progress_bar,
            logger=logger,
        )
