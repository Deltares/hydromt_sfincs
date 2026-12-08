import logging
from os.path import join
from pathlib import Path
from typing import TYPE_CHECKING, List, Union

import geopandas as gpd
import numpy as np
import pandas as pd

from hydromt import hydromt_step
from hydromt.gis.vector import GeoDataset

from hydromt_sfincs import readers, workflows, writers

from .boundary_conditions import SfincsBoundaryBase

if TYPE_CHECKING:
    from hydromt_sfincs import SfincsModel

logger = logging.getLogger(f"hydromt.{__name__}")


class SfincsDischargePoints(SfincsBoundaryBase):
    """Discharge point component for SFINCS models.

    This component handles reading and writing of discharge points and their
    associated time series data in SFINCS format, including both ASCII and netCDF files.
    """

    _default_varname = "dis"

    def __init__(self, model: "SfincsModel"):
        super().__init__(model)

    @property
    def gdf(self) -> gpd.GeoDataFrame:
        if self.nr_points == 0:
            return gpd.GeoDataFrame()

        g = self.data.vector.to_gdf().copy()

        if "name" not in g.columns:
            g["name"] = [f"Point_{i+1:03d}" for i in range(len(g))]

        # enforce no missing names
        if g["name"].isna().any():
            missing = g["name"].isna()
            g.loc[missing, "name"] = [
                f"Point_{i+1:03d}" for i in missing[missing].index
            ]
        return g

    @property
    def list_names(self):
        """Return list of point names for display purposes."""
        if self.nr_points == 0:
            return []
        return self.gdf["name"].tolist()

    def read(self, format: str = None):
        """Read SFINCS discharge points (.dis, .src files) or netcdf file.

        The format of the discharge conditions files can be specified,
        otherwise it is determined from the model configuration.

        Parameters
        ----------
        format : str, optional
            Format of the discharge files, "asc" or "netcdf".
        """

        if format is None:
            if self.model.config.get("netsrcdisfile"):
                format = "netcdf"
            else:
                format = "asc"

        if format == "asc":
            gdf = self.read_discharge_points()
            # Check if there are any points
            if not gdf.empty:
                df = self.read_discharge_timeseries()
                self.set(df=df, gdf=gdf, merge=False, drop_duplicates=False)
        elif format == "netcdf":
            # Read netcdf file
            da = self.read_discharge_conditions_netcdf()
            self.set(geodataset=da, merge=False, drop_duplicates=False)

    def read_discharge_points(self, filename: str | Path = None):
        """Read SFINCS discharge points (.src) file"""

        # Check that read mode is on
        self.root._assert_read_mode()

        # Get absolute file name and set it in config if crsfile is not None
        abs_file_path = self.model.config.get_set_file_variable(
            "srcfile", value=filename
        )

        # Check if abs_file_path is None
        if abs_file_path is None:
            # File name not defined
            return gpd.GeoDataFrame()

        # Check if src file exists
        if not abs_file_path.exists():
            raise FileNotFoundError(f"Discharge points file not found: {abs_file_path}")

        # Read src file
        gdf = readers.read_xyn(abs_file_path, crs=self.model.crs)
        return gdf

    def read_discharge_timeseries(self, filename: str | Path = None):
        """Read SFINCS discharge condition timeseries (.dis) file"""

        # Check that read mode is on
        self.root._assert_read_mode()

        # Get absolute file name and set it in config if crsfile is not None
        abs_file_path = self.model.config.get_set_file_variable(
            "disfile", value=filename
        )

        # Check if abs_file_path is None
        if abs_file_path is None:
            # File name not defined
            return

        # Check if dis file exists
        if not abs_file_path.exists():
            raise FileNotFoundError(
                f"Discharge timeseries file not found: {abs_file_path}"
            )

        # Read dis file (this creates one DataFrame with all timeseries)
        df = readers.read_timeseries(abs_file_path, tref=self.model.config.get("tref"))
        df.index.name = "time"
        df.columns.name = "index"
        return df

    def read_discharge_conditions_netcdf(self, filename: str | Path = None):
        """Read SFINCS discharge conditions netcdf file"""

        # Check that read mode is on
        self.root._assert_read_mode()

        # Get absolute file name and set it in config if netsrcdisfile is not None
        abs_file_path = self.model.config.get_set_file_variable(
            "netsrcdisfile", value=filename
        )

        # Check if abs_file_path is None
        if abs_file_path is None:
            # File name not defined
            return

        # Check if netsrcdisfile exists
        if not abs_file_path.exists():
            raise FileNotFoundError(
                f"discharge condition netcdf file not found: {abs_file_path}"
            )

        # Read netcdf file
        ds = GeoDataset.from_netcdf(abs_file_path, crs=self.model.crs, chunks="auto")

        # rename variables to match hydromt-sfincs naming
        ds = ds.rename({"stations": "index"}) if "stations" in ds.dims else ds
        ds = ds.rename({"discharge": "dis"}) if "discharge" in ds.data_vars else ds

        return ds

    def write(self, format: str = None):
        """Write SFINCS discharges (.src, .dis files) or netcdf file.

        The format of the discharge files can be specified,
        otherwise it is determined from the model configuration.

        Parameters
        ----------
        format : str, optional
            Format of the discharge files, "asc" (default), or "netcdf".
        """

        if self.nr_points == 0:
            # There are no discharge points
            return

        if format is None:
            if self.model.config.get("netsrcdisfile"):
                format = "netcdf"
            else:
                format = "asc"

        if format == "asc":
            self.write_discharge_points()
            self.write_discharge_timeseries()
        else:
            self.write_discharge_conditions_netcdf()

        if self.model.write_gis:
            writers.write_vector(
                self.gdf,
                name="dis",
                root=join(self.model.root.path, "gis"),
            )

    def write_discharge_points(self, filename: str | Path = None):
        """Write SFINCS discharge points (.src) file"""

        # Check that write mode is on
        self.root._assert_write_mode()

        # Get absolute file name and set it in config if bndfile is not None
        abs_file_path = self.model.config.get_set_file_variable(
            "srcfile", value=filename, default="sfincs.src"
        )

        # Create parent directories if they do not exist
        abs_file_path.parent.mkdir(parents=True, exist_ok=True)

        # Write src file
        # Change precision of coordinates according to crs
        if self.model.crs.is_geographic:
            fmt = "%11.6f"
        else:
            fmt = "%11.1f"

        writers.write_xyn(abs_file_path, self.gdf, fmt=fmt)

    def write_discharge_timeseries(self, filename: str | Path = None):
        """Write SFINCS discharge timeseries (.dis) file"""

        # Check that write mode is on
        self.root._assert_write_mode()

        # Get absolute file name and set it in config if disfile is not None
        abs_file_path = self.model.config.get_set_file_variable(
            "disfile", value=filename, default="sfincs.dis"
        )

        # Create parent directories if they do not exist
        abs_file_path.parent.mkdir(parents=True, exist_ok=True)

        # parse data to dataframe
        da = self.data["dis"].transpose("time", ...)
        df = da.to_pandas()

        # Write to file
        writers.write_timeseries(abs_file_path, df, self.model.config.get("tref"))

    def write_discharge_conditions_netcdf(self, filename: str | Path = None):
        """Write SFINCS discharge conditions netcdf file"""

        # Check that write mode is on
        self.root._assert_write_mode()

        # Get absolute file name and set it in config if netsrcdisfile is not None
        abs_file_path = self.model.config.get_set_file_variable(
            "netsrcdisfile", value=filename, default="sfincs_netsrcdisfile.nc"
        )

        # Create parent directories if they do not exist
        abs_file_path.parent.mkdir(parents=True, exist_ok=True)

        # Check if abs_file_path is None
        if abs_file_path is None:
            # File name not defined
            return

        ds = self.data.load()

        tref = self.model.config.get("tref")
        tref_str = tref.strftime("%Y-%m-%d %H:%M:%S")

        encoding = dict(time={"units": f"minutes since {tref_str}", "dtype": "float64"})

        # rename variables to match sfincs naming
        ds = ds.rename({"index": "stations"}) if "index" in ds.dims else ds
        ds = ds.rename({"dis": "discharge"}) if "dis" in ds.data_vars else ds

        # Write netcdf file safely (might get locked, e..g in other notebooks)
        final_path = writers.write_netcdf_safely(ds, abs_file_path, encoding=encoding)
        if final_path != abs_file_path:
            self.model.config.set("netsrcdisfile", final_path.name)

    def delete(self, index: Union[int, List[int]]):
        "Delete boundary points and clear config when no points remain."
        super().delete(index)
        if self.nr_points == 0:
            self.model.config.set("srcfile", None)
            self.model.config.set("disfile", None)
            self.model.config.set("netsrcdisfile", None)

    def clear(self):
        "Clear boundary points and unset associated config keys."
        super().clear()
        self.model.config.set("srcfile", None)
        self.model.config.set("disfile", None)
        self.model.config.set("netsrcdisfile", None)

    @hydromt_step
    def create_timeseries(
        self,
        index: Union[int, List[int]] = None,
        shape: str = "constant",
        timestep: float = 600.0,
        offset: float = 0.0,
        amplitude: float = 1.0,
        phase: float = 0.0,
        period: float = 43200.0,
        peak: float = 1.0,
        tpeak: float = 86400.0,
        duration: float = 43200.0,
    ):
        """Applies time series discharges for each point
        Create numpy datetime64 array for time series with python datetime.datetime objects

        Parameters
        ----------
        shape : str
            Shape of the time series. Options are "constant", "sine", or "gaussian".
        timestep : float
            Time step [s]
        offset : float
            Offset of the time series [m]
        amplitude : float
            Amplitude of the sine wave [m]
        phase : float
            Phase of the sine wave [degrees]
        period : float
            Period of the sine wave [s]
        peak : float
            Peak of the Gaussian wave [m]
        tpeak : float
            Time of the peak of the Gaussian wave [s] with respect to the model reference time
        duration : float
            Duration of the Gaussian wave [s]
        """

        if self.nr_points == 0:
            raise ValueError(
                "Cannot create timeseries without existing discharge points"
            )

        t0 = np.datetime64(self.model.config.get("tstart"))
        t1 = np.datetime64(self.model.config.get("tstop"))
        if shape == "constant":
            dt = np.timedelta64(int((t1 - t0).astype(float) / 1e6), "s")
        else:
            dt = np.timedelta64(int(timestep), "s")
        time = np.arange(t0, t1 + dt, dt)
        dtsec = dt.astype(float)
        # Convert time to seconds since tref
        tsec = (
            (time - np.datetime64(self.model.config.get("tref")))
            .astype("timedelta64[s]")
            .astype(float)
        )
        nt = len(tsec)
        if shape == "constant":
            q = [offset] * nt
        elif shape == "sine":
            q = offset + amplitude * np.sin(
                2 * np.pi * tsec / period + phase * np.pi / 180
            )
        elif shape == "gaussian":
            q = offset + peak * np.exp(-(((tsec - tpeak) / (0.25 * duration)) ** 2))
        else:
            raise NotImplementedError(
                f"Shape '{shape}' is not implemented. Use 'constant', 'sine', or 'gaussian'."
            )

        times = pd.date_range(
            start=t0, end=t1, freq=pd.tseries.offsets.DateOffset(seconds=dtsec)
        )

        if index is None:
            index = list(self.data.index.values)
        elif not isinstance(index, list):
            index = [index]

        # Create DataFrame: rows = time, columns = locations (index), values = q (same for all)
        df = pd.DataFrame(
            data=np.tile(q, (len(index), 1)).T, index=times, columns=index
        )

        # Call set_timeseries to update your object's data
        self.set_timeseries(df)

    @hydromt_step
    def create(
        self,
        geodataset=None,
        timeseries=None,
        locations=None,
        merge=True,
        buffer: float = None,
        drop_duplicates: bool = True,
    ):
        """Setup discharge forcing.

        Discharge timeseries are read from a `geodataset` (geospatial point timeseries)
        or a tabular `timeseries` dataframe. At least one of these must be provided.

        The tabular timeseries data is combined with `locations` if provided,
        or with existing 'src' locations if previously set, e.g., with the
        `setup_river_inflow` method.

        Adds model layers:

        * **dis** forcing: discharge time series [m3/s]

        Parameters
        ----------
        geodataset: str, Path, xr.Dataset, optional
            Path, data source name, or xarray data object for geospatial point timeseries.
        timeseries: str, Path, pd.DataFrame, optional
            Path, data source name, or pandas data object for tabular timeseries.
        locations: str, Path, gpd.GeoDataFrame, optional
            Path, data source name, or geopandas object for bnd point locations.
            It should contain a 'index' column matching the column names in `timeseries`.
        merge : bool, optional
            If True, merge locations with existing forcing data, by default True.
        buffer: float, optional
            Buffer [m] around model boundary within the model region
            select discharge gauges, by default None.
        drop_duplicates : bool, optional
            If True, drop duplicate points in gdf based on 'name' column or geometry.

        See Also
        --------
        setup_river_inflow
        """

        gdf_locs, df_ts = None, None
        tstart, tstop = self.model.get_model_time()  # model time
        # buffer
        region = self.model.region
        if buffer is not None:  # TODO this assumes the model crs is projected
            region = region.boundary.buffer(buffer).clip(self.model.region)
        # read discharge data from geodataset or geodataframe
        if geodataset is not None:
            # read and clip data in time & space
            da = self.data_catalog.get_geodataset(
                geodataset,
                geom=region,
                variables=["discharge"],
                time_range={"start": tstart, "end": tstop, "inclusive": True},
            )
            df_ts = da.transpose(..., da.vector.index_dim).to_pandas()
            gdf_locs = da.vector.to_gdf()
        elif timeseries is not None:
            df_ts = self.data_catalog.get_dataframe(
                timeseries,
                time_range={"start": tstart, "end": tstop, "inclusive": True},
                source_kwargs={
                    "driver": {
                        "name": "pandas",
                        "options": {"index_col": 0, "parse_dates": True},
                    }
                },
            )
            df_ts.columns = df_ts.columns.map(int)  # parse column names to integers

        # read location data (if not already read from geodataset)
        if gdf_locs is None and locations is not None:
            gdf_locs = self.data_catalog.get_geodataframe(
                locations,
                geom=region,
            ).to_crs(self.model.crs)
            if "index" in gdf_locs.columns:
                gdf_locs = gdf_locs.set_index("index")
            # filter df_ts timeseries based on gdf_locs index
            # this allows to use a subset of the locations in the timeseries
            if df_ts is not None and np.isin(gdf_locs.index, df_ts.columns).all():
                df_ts = df_ts.reindex(gdf_locs.index, axis=1, fill_value=0)
        elif gdf_locs is None and self.data is not None:
            logger.info(
                "No locations provided, using existing discharge points from data."
            )
            # gdf_locs = self.data.vector.to_gdf() #NOTE this is now done in set_timeseries ...
        elif gdf_locs is None:
            raise ValueError("No discharge boundary (src) points provided.")

        self.set(df=df_ts, gdf=gdf_locs, merge=merge, drop_duplicates=drop_duplicates)
        # update config
        if geodataset is not None:
            # if a geodataset is used, keep the format to netcdf
            self.model.config.set("netsrcdisfile", "sfincs_netsrcdisfile.nc")
        else:
            self.model.config.set("srcfile", "sfincs.src")
            self.model.config.set("disfile", "sfincs.dis")

    def create_from_grid(
        self,
        discharge,
        locations=None,
        uparea=None,
        wdw=1,
        rel_error=0.05,
        abs_error=50,
    ):
        """Create discharge forcing based on a gridded discharge dataset.

        Discharge boundary timesereis are read from the `discharge` dataset
        with gridded discharge time series data.

        The `locations` are snapped to the `uparea` grid if provided based their
        uparea attribute. If not provided, the nearest grid cell is used.

        Adds model layers:

        * **dis** forcing: discharge time series [m3/s]

        Adds meta layer (not used by SFINCS):

        * **src_snapped** geom: snapped gauge location on discharge grid

        Parameters
        ----------
        discharge: str, Path, xr.DataArray optional
            Path,  data source name or xarray data object for gridded discharge timeseries dataset.

            * Required variables: ['discharge' (m3/s)]
            * Required coordinates: ['time', 'y', 'x']
        locations: str, Path, gpd.GeoDataFrame, optional
            Path, data source name, or geopandas data object for point location dataset.
            Not required if point location have previously been set, e.g. using the
            :py:meth:`~hydromt_sfincs.SfincsModel.setup_river_inflow` method.

            * Required variables: ['uparea' (km2)]
        uparea: str, Path, optional
            Path, data source name, or xarray data object for upstream area grid.

            * Required variables: ['uparea' (km2)]
        wdw: int, optional
            Window size in number of cells around discharge boundary locations
            to snap to, only used if ``uparea`` is provided. By default 1.
        rel_error, abs_error: float, optional
            Maximum relative error (default 0.05) and absolute error (default 50 km2)
            between the discharge boundary location upstream area and the upstream area of
            the best fit grid cell, only used if "discharge" geoms has a "uparea" column.

        See Also
        --------
        setup_river_inflow
        """
        tstart, tstop = self.model.get_model_time()
        if locations is not None:
            gdf = self.data_catalog.get_geodataframe(
                locations, geom=self.model.region, assert_gtype="Point"
            ).to_crs(self.model.crs)
        elif self.nr_points > 0:
            # TODO check how to store the uparea for points that were created earlier
            # previously we stored it in a geojson file in the gis folder
            gdf = self.gdf
        else:
            raise ValueError("No discharge boundary (src) points provided.")

        # read data
        ds = self.data_catalog.get_rasterdataset(
            discharge,
            bbox=self.model.bbox,
            buffer=2,
            time_range={"start": tstart, "end": tstop, "inclusive": True},  # model time
            variables=["discharge"],
            single_var_as_array=False,
        )
        if uparea is not None and "uparea" in gdf.columns:
            da_upa = self.data_catalog.get_rasterdataset(
                uparea,
                bbox=self.model.bbox,
                buffer=2,
                variables=["uparea"],
            )
            # make sure ds and da_upa align
            ds["uparea"] = da_upa.raster.reproject_like(ds, method="nearest")
        elif "uparea" not in gdf.columns:
            logger.warning('No "uparea" column found in location data.')

        # TODO use hydromt core method
        ds_snapped = workflows.snap_discharge(
            ds=ds,
            gdf=gdf,
            wdw=wdw,
            rel_error=rel_error,
            abs_error=abs_error,
            uparea_name="uparea",
            discharge_name="discharge",
            logger=logger,
        )
        # set zeros for src points without matching discharge
        da_q = ds_snapped["discharge"].reindex(index=gdf.index, fill_value=0).fillna(0)
        df_q = da_q.transpose("time", ...).to_pandas()
        # update forcing, note this overwrites any existing discharge timeseries
        self.set(df=df_q, gdf=gdf, merge=False)
        # make sure to update the config to use netcdf format for discharge conditions,
        # since then we can store more attributes like the uparea
        self.model.config.update(
            {
                "netsrcdisfile": "sfincs_netsrcdisfile.nc",
                "srcfile": None,
                "disfile": None,
            }
        )

        # TODO do we want to keep the snapped geometries in the model?
        # self.set_geoms(ds_snapped.vector.to_gdf(), "src_snapped")
