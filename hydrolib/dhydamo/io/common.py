"""DataFrames and GeoDataFrames with required columns and a geometry type check."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Hashable
from pathlib import Path
from types import ModuleType, UnionType
from typing import Any, TypeVar

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import CRS
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from hydrolib.dhydamo.geometry import spatial

logger = logging.getLogger(__name__)

_Frame = TypeVar("_Frame", bound=pd.DataFrame)

# The most rows a message names; it gives the count of the rest.
_MAX_ROW_NAMES = 10


def _is_empty(values: pd.Series) -> pd.Series:
    """Return which *values* are empty: missing, or only whitespace."""
    return values.isna() | (values.astype(str).str.strip() == "")


def _row_names(df: pd.DataFrame, rows: pd.Series) -> str:
    """Name the selected *rows* of *df* by ``globalid``, or by index without it.

    Names at most `_MAX_ROW_NAMES` rows, then says how many more there are.
    """
    names = df.loc[rows, "globalid"] if "globalid" in df.columns else df.index[rows]
    shown = ", ".join(str(name) for name in names[:_MAX_ROW_NAMES])
    if len(names) > _MAX_ROW_NAMES:
        return f"{shown} and {len(names) - _MAX_ROW_NAMES} more"
    return shown


def _points_to_lines(
    layer: gpd.GeoDataFrame,
    groupby_column: str,
    order_column: str | None,
    check_3d: bool,
) -> tuple[list[pd.Series], list[LineString]]:
    """Group 3D points into LineStrings, one per `groupby_column` value, ordered by `order_column`.

    Returns the fields (first row of each group) and the line geometries.
    Groups with fewer than two points are skipped with a warning.
    """
    if groupby_column not in layer.columns:
        raise ValueError(
            f'Column "{groupby_column}" not found; it groups the points into lines.'
        )
    if order_column is None:
        raise ValueError("No column given to order the points of a line.")
    if order_column not in layer.columns:
        raise ValueError(
            f'Column "{order_column}" not found; it orders the points of a line.'
        )

    geom_types = layer.geometry.geom_type.unique()
    if len(geom_types) != 1 or geom_types[0] != "Point":
        raise ValueError("Can only group Points to LineString")
    if check_3d and np.isnan(layer.geometry.z.to_numpy()).any():
        raise ValueError("All geometries need to have a Z coordinate")
    # groupby would drop missing values silently and make a line of blank ones
    empty = _is_empty(layer[groupby_column])
    if empty.any():
        raise ValueError(
            f'Column "{groupby_column}" is empty in {int(empty.sum())} row(s): '
            f"{_row_names(layer, empty)}. It groups the points into lines."
        )

    geometries = []
    fields = []
    for groupname, group in layer.groupby(groupby_column, sort=False):
        if len(group) < 2:
            logger.warning(
                'Ignoring %s "%s": contains less than two points.',
                groupby_column,
                groupname,
            )
            continue
        group = group.sort_values(order_column)
        geometries.append(LineString(group.geometry.tolist()))
        fields.append(group.iloc[0, :])
    return fields, geometries


def _fill_from_globalid(df: pd.DataFrame, column: str, layer_name: str) -> None:
    """Fill a missing or empty *column* in place from ``globalid``, with a warning.

    An absent column is copied from ``globalid``; empty values (missing, or only
    whitespace) in a column that is present are filled from it. Without a
    ``globalid`` column nothing changes. The warning names the layer and the filled
    rows, by ``globalid``.
    """
    if "globalid" not in df.columns:
        return
    if column in df.columns:
        empty = _is_empty(df[column])
        df[column] = df[column].mask(empty, df["globalid"])
    else:
        empty = pd.Series(True, index=df.index)
        df[column] = df["globalid"]
    if empty.any():
        logger.warning(
            'HyDAMO layer "%s": filled "%s" from "globalid" in %d row(s): %s',
            layer_name,
            column,
            int(empty.sum()),
            _row_names(df, empty),
        )


def _check_identity(df: pd.DataFrame, column: str) -> None:
    """Raise if the identity *column* is missing, or empty in some rows.

    The identity is a table's index and the id of its model objects, so every row
    needs one. Whitespace counts as empty. The rows are named by ``globalid``.

    Raises
    ------
    KeyError
        If *column* is missing.
    ValueError
        If *column* is empty in some rows.
    """
    if column not in df.columns:
        raise KeyError(f'Column "{column}" not found; it is the identity of the table.')
    empty = _is_empty(df[column])
    if empty.any():
        raise ValueError(
            f'Column "{column}" is empty in {int(empty.sum())} row(s): '
            f"{_row_names(df, empty)}. It is the identity of the table: "
            "the index and the id of its model objects."
        )


def _rename_columns(
    df: _Frame, column_mapping: dict[str, str], layer_name: str
) -> _Frame:
    """Return *df* with its columns renamed by *column_mapping*, without duplicate labels.

    When the layer also has a column under a rename's target name (e.g. a column of an
    older DAMO version that a file still carries), the renamed column wins and the
    other one is dropped, with a warning. Without this, both would end up under the
    same label and the column order would decide which one is read.
    """
    stale = []
    for source, target in column_mapping.items():
        if (
            source in df.columns
            and target in df.columns
            and target not in column_mapping
        ):
            logger.warning(
                'HyDAMO layer "%s" has both "%s" and "%s"; reading "%s" as "%s" and '
                'ignoring the "%s" column.',
                layer_name,
                source,
                target,
                source,
                target,
                target,
            )
            stale.append(target)
    return df.drop(columns=stale).rename(columns=column_mapping)


def _make_index_unique(gdf: pd.DataFrame, index_col: str) -> None:
    """Suffix repeated `index_col` values in place (`_1`, `_2`, ...); the first occurrence keeps its id.

    A suffix that is already a value in the column is skipped, so ``ST2, ST2, ST2_1``
    becomes ``ST2, ST2_2, ST2_1``.
    """
    duplicated = gdf.duplicated(subset=index_col, keep="first")
    if not duplicated.any():
        return
    logger.warning(
        "Index column '%s' contains duplicates (%s). Adding a suffix to make it unique.",
        index_col,
        list(gdf.loc[duplicated, index_col].unique()),
    )
    taken = set(gdf[index_col])
    for row_index in gdf.index[duplicated]:
        dupe_id = gdf.loc[row_index, index_col]
        number = 1
        while f"{dupe_id}_{number}" in taken:
            number += 1
        new_id = f"{dupe_id}_{number}"
        taken.add(new_id)
        gdf.loc[row_index, index_col] = new_id


class ExtendedGeoDataFrame(gpd.GeoDataFrame):
    """GeoDataFrame with required columns and a required geometry type.

    The data is replaced in place (see `set_data`), so references to the object, e.g.
    from a HyDAMO object, stay valid.

    Parameters
    ----------
    geotype : type[BaseGeometry] or UnionType
        Required geometry class, or a union of classes such as ``Polygon | MultiPolygon``.
    required_columns : str or list[str], optional
        Columns the data must have. Defaults to None: no required columns.
    logger : ModuleType or logging.Logger, optional
        Not used. Defaults to the ``logging`` module.
    *args, **kwargs
        Passed on to ``gpd.GeoDataFrame``.
    """

    # normal properties
    # _metadata exists at runtime, but types-geopandas does not declare it
    _metadata = ["required_columns", "geotype"] + gpd.GeoDataFrame._metadata  # type: ignore[attr-defined]

    # args and kwargs are passed on to GeoDataFrame, which pandas also calls with its own arguments
    def __init__(
        self,
        # a geometry class, or a union of them such as Polygon | MultiPolygon
        geotype: type[BaseGeometry] | UnionType,
        required_columns: str | list[str] | None = None,
        logger: ModuleType | logging.Logger = logging,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        # Check type
        if required_columns is None:
            required_columns = []
        elif not isinstance(required_columns, list):
            required_columns = [required_columns]

        # Add required columns to column list
        if "columns" in kwargs:
            kwargs["columns"] += required_columns
        else:
            kwargs["columns"] = required_columns

        super().__init__(*args, **kwargs)

        self.required_columns = required_columns[:]
        self.geotype = geotype

    # (Geo)pandas builds the result of an operation such as drop, df[[...]], apply or astype
    # with cls(data, ...). __init__ takes geotype as its first argument, so that call would give
    # an empty frame. Build the result with GeoDataFrame.__init__ instead.
    @classmethod
    def _geodataframe_constructor_with_fallback(
        cls, *args: Any, **kwargs: Any
    ) -> pd.DataFrame | ExtendedGeoDataFrame:
        """Build the result of a (Geo)pandas operation; a DataFrame if it has no geometry column."""
        edf = cls.__new__(cls)
        gpd.GeoDataFrame.__init__(edf, *args, **kwargs)
        if not (edf.dtypes == "geometry").any():
            return pd.DataFrame(edf)
        # __finalize__ copies the geometry type and required columns of the original afterwards
        edf.required_columns = []
        edf.geotype = BaseGeometry
        return edf

    # pandas-stubs marks DataFrame.copy as final; this override keeps the geotype and required columns
    def copy(self, deep: bool = True) -> ExtendedGeoDataFrame:  # type: ignore[misc]
        """Return a copy that keeps the geometry type, the required columns, the CRS and the dtypes."""
        if (self.dtypes == "geometry").any():
            edf = super().copy(deep=deep)
        else:
            # Without a geometry column (before set_data) GeoDataFrame.copy gives a plain DataFrame
            edf = ExtendedGeoDataFrame(
                geotype=self.geotype,
                data=pd.DataFrame(self).copy(deep=deep),
                columns=self.columns.tolist(),
            )
        # __finalize__ shares the list with the original; give the copy its own
        edf.required_columns = self.required_columns[:]
        return edf

    def delete_all(self) -> None:
        """Remove all rows, in place."""
        if not self.empty:
            # inplace: returning a copy of an ExtendedGeoDataFrame gives a plain GeoDataFrame
            self.drop(self.index, inplace=True)  # noqa: PD002

    def read_shp(
        self,
        path: str | Path,
        index_col: str | None = None,
        column_mapping: dict | None = None,
        check_columns: bool = True,
        proj_crs: CRS | str | None = None,
        clip: Polygon | MultiPolygon | None = None,
        check_geotype: bool = True,
        id_col: str = "code",
        filter_cols: bool = False,
        filter_rows: dict[str, object] | None = None,
    ) -> None:
        """Read a shapefile (or another file geopandas can read) into this object, in place.

        Features without a geometry are dropped.

        Parameters
        ----------
        path : str or Path
            File to read.
        index_col : str, optional
            Column to use as index. Defaults to None: keep the index of the file.
        column_mapping : dict, optional
            Renames columns, from old to new name. Defaults to None.
        check_columns : bool, optional
            Check that the required columns are present. Defaults to True.
        proj_crs : CRS or str, optional
            Reproject to this CRS. Defaults to None: keep the CRS of the file.
        clip : Polygon or MultiPolygon, optional
            Keep only the features that intersect this geometry. Defaults to None.
        check_geotype : bool, optional
            Check the geometry type. Defaults to True.
        id_col : str, optional
            Not used. Defaults to ``"code"``.
        filter_cols : bool, optional
            Keep only the required columns. Defaults to False.
        filter_rows : dict[str, object], optional
            Keep only the rows with these values, as ``{column: value}``. Defaults to None.

        Raises
        ------
        OSError
            If the file has no features with a geometry.
        """
        # Read GeoDataFrame
        gdf = gpd.read_file(path)

        # Only keep required columns
        if filter_cols:
            logger.info("Filtering required column keys")
            gdf = gdf.drop(
                columns=gdf.columns[~gdf.columns.isin(self.required_columns)]
            )

        # filter out rows on key/value pairs if required
        if filter_rows is not None:
            logger.info("Filter rows using key value pairs")
            filtered = (gdf[list(filter_rows)] == pd.Series(filter_rows)).all(axis=1)
            gdf = gdf[filtered]

        # Drop features without geometry
        total_features = len(gdf)
        gdf = gdf.drop(gdf.index[gdf.geometry.isna()])  # temporary fix
        missing_features = len(gdf.index[gdf.geometry.isna()])
        logger.debug(
            f"{missing_features} out of {total_features} do not have a geometry"
        )

        # Rename columns:
        if column_mapping is not None:
            gdf = gdf.rename(columns=column_mapping)

        # Check number of entries
        if gdf.empty:
            raise OSError("Imported shapefile contains no rows.")

        # Add data to class GeoDataFrame
        self.set_data(
            gdf,
            index_col=index_col,
            check_columns=check_columns,
            check_geotype=check_geotype,
        )

        # Clip if extent is provided
        if clip is not None:
            self.clip(clip)

        # To re-project CRS system to projected CRS, first all empty geometries should be dropped
        if proj_crs is not None:
            self.check_projection(proj_crs)
        else:
            logger.debug("No projected CRS is given in ini-file")

    def _drop_columns_not_in(self, data: pd.DataFrame) -> None:
        """Remove the columns that *data* doesn't have, in place."""
        stale = [column for column in self.columns if column not in data.columns]
        if stale:
            # inplace: returning a copy loses the Extended class
            self.drop(columns=stale, inplace=True)  # noqa: PD002

    def set_data(
        self,
        gdf: gpd.GeoDataFrame,
        index_col: str | None = None,
        check_columns: bool = True,
        check_geotype: bool = True,
    ) -> None:
        """Replace the data with that of a GeoDataFrame, in place.

        Rows and columns that *gdf* doesn't have are removed.

        Parameters
        ----------
        gdf : gpd.GeoDataFrame
            New data.
        index_col : str, optional
            Column to use as index. Defaults to None: keep the index of ``gdf``.
        check_columns : bool, optional
            Check that the required columns are present. Defaults to True.
        check_geotype : bool, optional
            Check the geometry type. Defaults to True.

        Raises
        ------
        KeyError
            If a required column is missing.
        TypeError
            If a geometry is not of the required type.
        """
        if not self.empty:
            self.delete_all()
        self._drop_columns_not_in(gdf)

        # Check columns
        if check_columns:
            self._check_columns(gdf)

        # Copy content
        for col, values in gdf.items():
            if str(values.dtype) == "geometry":
                # inplace: returning a copy of an ExtendedGeoDataFrame gives a plain GeoDataFrame
                self.set_geometry(values.to_numpy(), inplace=True)
            else:
                self[col] = values.to_numpy()

        if index_col is None:
            self.index = gdf.index
            self.index.name = gdf.index.name

        else:
            self.index = gdf[index_col]
            self.index.name = index_col

        # Check geometry types
        if check_geotype:
            self._check_geotype()

    def _check_columns(self, gdf: pd.DataFrame) -> None:
        """Raise a KeyError if a required column is missing from ``gdf``."""
        present_columns = gdf.columns.tolist()
        for column in self.required_columns:
            # TODO: geopackages don't support very long names. Only give an error if the first 25
            # characters don't occur, otherwise lengthen the column name (not implemented yet).
            if column not in present_columns:
                raise KeyError(
                    'Column "{}" not found. Got {}, Expected at least {}'.format(
                        column,
                        ", ".join(present_columns),
                        ", ".join(self.required_columns),
                    )
                )

    def _check_geotype(self) -> None:
        """Raise a TypeError if a geometry is not of the required type."""
        if not all(isinstance(geo, self.geotype) for geo in self.geometry):
            # a union like Polygon | MultiPolygon has no usable __name__ (Python 3.14 gives "Union")
            if isinstance(self.geotype, type):
                geotype_name = self.geotype.__name__
            else:
                geotype_name = str(self.geotype)
            found_types = self.geometry.type.unique().tolist()
            raise TypeError(
                f'Geometrytype "{geotype_name}" required. The input shapefile has geometry type(s) {found_types}.'
            )

    def show_gpkg(self, gpkg_path: str | Path) -> None:
        """Log the layers of a GeoPackage, with their geometry type and size.

        Parameters
        ----------
        gpkg_path : str or Path
            GeoPackage to show.

        Raises
        ------
        OSError
            If the file does not exist.
        """
        if not Path(gpkg_path).exists():
            raise OSError(f'File not found: "{gpkg_path}"')

        if isinstance(gpkg_path, Path):
            gpkg_path = str(gpkg_path)

        layerlist = gpd.list_layers(gpkg_path).name.tolist()
        logger.info(
            "Content of gpkg-file %s, containing %d layers:",
            gpkg_path,
            len(layerlist),
        )
        logger.info(
            "\tINDEX\t|\tNAME                        \t|\tGEOM_TYPE      \t|\t NFEATURES\t|\t   NFIELDS"
        )
        for laynum, layer_name in enumerate(layerlist):
            layer = gpd.read_file(gpkg_path, layer=layer_name)
            if layer.empty:
                logger.warning('Layer "%s" is empty.', layer_name)
                continue

            nfields = len(layer.columns)
            nfeatures = layer.shape[0]

            if isinstance(layer, gpd.GeoDataFrame):
                geom_type = layer.geom_type.iloc[0]
                if geom_type is None:
                    geom_type = "None"
            else:
                geom_type = "None"

            logger.info(
                "\t%5d\t|\t%30s\t|\t%s\t|\t%10d\t|\t%10d",
                laynum,
                layer_name,
                geom_type,
                nfeatures,
                nfields,
            )

    def read_gpkg_layer(
        self,
        gpkg_path: str | Path,
        layer_name: str,
        index_col: str | None = None,
        groupby_column: str | None = None,
        order_column: str | None = None,
        id_col: str = "code",
        column_mapping: dict | None = None,
        check_columns: bool = True,
        check_geotype: bool = True,
        clip: Polygon | MultiPolygon | None = None,
        cliptype: str = "select",
        check_3d: bool = True,
    ) -> None:
        """Read a GeoPackage layer into this object (deprecated).

        Use ``HyDAMO.load_from_gpkg()`` to load DAMO data.
        """
        warnings.warn(
            "read_gpkg_layer() is deprecated and will be removed in a future release. "
            "Use HyDAMO.load_from_gpkg() to load DAMO-formatted GeoPackages.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._read_gpkg_layer(
            gpkg_path=gpkg_path,
            layer_name=layer_name,
            index_col=index_col,
            groupby_column=groupby_column,
            order_column=order_column,
            id_col=id_col,
            column_mapping=column_mapping,
            check_columns=check_columns,
            check_geotype=check_geotype,
            clip=clip,
            cliptype=cliptype,
            check_3d=check_3d,
        )

    def _read_gpkg_layer(
        self,
        gpkg_path: str | Path,
        layer_name: str,
        index_col: str | None = None,
        groupby_column: str | None = None,
        order_column: str | None = None,
        id_col: str = "code",
        column_mapping: dict | None = None,
        fill_from_globalid: str | None = None,
        identity_column: str | None = None,
        check_columns: bool = True,
        check_geotype: bool = True,
        clip: Polygon | MultiPolygon | None = None,
        cliptype: str = "select",
        check_3d: bool = True,
    ) -> None:
        if not Path(gpkg_path).exists():
            raise OSError(f'File not found: "{gpkg_path}"')

        if isinstance(gpkg_path, Path):
            gpkg_path = str(gpkg_path)

        if layer_name.lower() not in map(
            str.lower, gpd.list_layers(gpkg_path).name.tolist()
        ):
            raise ValueError(f'Layer "{layer_name}" does not exist in: "{gpkg_path}"')

        layer = gpd.read_file(gpkg_path, layer=layer_name, engine="pyogrio")
        layer.columns = [col.lower() for col in layer.columns]
        # Rename first, so that the renames also apply to the columns that group
        # and order points into lines.
        if column_mapping is not None:
            layer = _rename_columns(layer, column_mapping, layer_name)
        columns = list(layer.columns)

        # Create geodataframe
        if groupby_column is not None:
            fields, geometries = _points_to_lines(
                layer, groupby_column, order_column, check_3d
            )
            gdf = gpd.GeoDataFrame(fields, columns=columns, geometry=geometries)
        else:
            gdf = gpd.GeoDataFrame(layer, columns=columns, geometry=layer.geometry)

        if fill_from_globalid is not None:
            _fill_from_globalid(gdf, fill_from_globalid, layer_name)

        if identity_column is not None:
            _check_identity(gdf, identity_column)

        if index_col is not None:
            _make_index_unique(gdf, index_col)

        # Add data to class GeoDataFrame
        self.set_data(
            gdf,
            index_col=index_col,
            check_columns=check_columns,
            check_geotype=check_geotype,
        )

        if clip is not None:
            self.clip(geometry=clip, cliptype=cliptype)

    # replaces GeoDataFrame.clip with an in-place clip or selection, with its own arguments;
    # mypy reports the override on the def line and on each incompatible argument
    def clip(  # type: ignore[override]
        self,
        geometry: Polygon | MultiPolygon,  # type: ignore[override]
        cliptype: str = "select",  # type: ignore[override]
        clip_and_drop: bool = True,
    ) -> None:
        """Keep only the features within a geometry, in place.

        Parameters
        ----------
        geometry : Polygon or MultiPolygon
            Area to keep.
        cliptype : str, optional
            ``"select"`` keeps the features that intersect the area, unchanged;
            ``"clip"`` cuts them off at its boundary. Defaults to ``"select"``.
        clip_and_drop : bool, optional
            With ``"clip"``: keep only parts of the original geometry types (e.g. no
            points where a line touches the boundary), and merge the parts of one
            feature into one multi-geometry. Defaults to True.

        Raises
        ------
        TypeError
            If the geometry is not a Polygon or MultiPolygon.
        ValueError
            If the cliptype is unknown, or no features are left.
        """
        if not isinstance(geometry, (Polygon, MultiPolygon)):
            raise TypeError("Expected geometry of type Polygon or MultiPolygon")

        # Clip if needed
        if cliptype == "clip":
            pre_geomtypes = self.geom_type.unique().tolist()
            if "Polygon" in pre_geomtypes and "MultiPolygon" not in pre_geomtypes:
                pre_geomtypes.append("MultiPolygon")
            if "MultiPolygon" in pre_geomtypes and "Polygon" not in pre_geomtypes:
                pre_geomtypes.append("Polygon")
            gdf = gpd.clip(self, gpd.GeoDataFrame(geometry=[geometry], crs=self.crs))
            if clip_and_drop:
                # Reduce to allowed
                gdf = gpd.GeoDataFrame(gdf, crs=gdf.crs)
                rem = gdf[~gdf.geom_type.isin(pre_geomtypes)]
                # Explode to deal with geometry collections
                rem = rem.explode(ignore_index=False, index_parts=False)
                rem = rem[rem.geom_type.isin(pre_geomtypes)]
                gdf = gpd.GeoDataFrame(
                    pd.concat(
                        [gdf[gdf.geom_type.isin(pre_geomtypes)], rem],
                        ignore_index=False,
                    ),
                    crs=gdf.crs,
                )
                # Merge duplicate indices to single multigeometry
                keep = []
                for idx, group in gdf.groupby(level=0, sort=False):
                    if len(group) == 1:
                        keep.append(group.iloc[0].copy())
                    elif len(group) > 1:
                        row = group.iloc[0].copy()
                        geoms = group.geometry.tolist()
                        geom = shapely.union_all(geoms)
                        if geom.geom_type not in pre_geomtypes:
                            logger.warning(
                                "Cannot deduplicate index '%s': clipping resulted in split geometries, using the first geometry.",
                                idx,
                            )
                            geom = geoms[0]
                        row["geometry"] = geom
                        keep.append(row)
                gdf = gpd.GeoDataFrame(keep, crs=gdf.crs)
        elif cliptype == "select":
            gdf = self.loc[self.intersects(geometry).to_numpy()]
        else:
            raise ValueError(
                f"Cliptype {cliptype} not recognized. Use 'clip' or 'select'."
            )
        if gdf.empty:
            raise ValueError("Found no features within extent geometry.")

        self.set_data(gdf)

    def check_projection(self, crs_out: CRS | str) -> None:
        """Reproject to a CRS, in place, if the data has another CRS."""
        if crs_out != self.crs:
            # inplace: returning a copy of an ExtendedGeoDataFrame gives a plain GeoDataFrame
            self.to_crs(crs_out, inplace=True)
        else:
            logger.info("OSM data has same projection as projected crs in ini-file")

    def branch_to_prof(
        self,
        offset: float = 0.0,
        vertex_end: bool = False,
        rename_col: str | None = None,
        prefix: str = "",
        suffix: str = "",
    ) -> ExtendedGeoDataFrame:
        """Return a point on each branch, e.g. to place a profile.

        Parameters
        ----------
        offset : float, optional
            Distance of the point from the start of the branch, or from its end with
            ``vertex_end``. Stored in the column ``offset``. Defaults to 0.0.
        vertex_end : bool, optional
            Measure ``offset`` from the end of the branch. Defaults to False.
        rename_col : str, optional
            Column with the branch id. It is copied to ``branch_id``, and the column gets
            ``prefix`` and ``suffix`` around the id. Defaults to None.
        prefix, suffix : str, optional
            Added around the id in ``rename_col``. Default to ``""``.

        Returns
        -------
        ExtendedGeoDataFrame
            Copy of the branches, with the points as geometry.

        Raises
        ------
        ValueError
            If ``rename_col`` does not exist.
        """
        gdf_out = self.copy()

        # interpolate over feature geometries
        # the offset from the end of each branch, or from its start
        chainage: pd.Series | float = offset
        if vertex_end:
            chainage = self.length - offset
        p = self.interpolate(chainage)
        gdf_out.geometry = p
        gdf_out["offset"] = chainage

        if rename_col is not None:
            try:
                gdf_out["branch_id"] = gdf_out[rename_col]
                gdf_out[rename_col] = [
                    f"{prefix}{g[1][rename_col]}{suffix}" for g in self.iterrows()
                ]
            except KeyError as err:
                raise ValueError(
                    f"Column rename with '{rename_col}' did not succeed."
                ) from err

        return gdf_out

    def merge_columns(self, col1: str, col2: str, rename_col: str) -> None:
        """Add two columns and store the result in a column, in place.

        Strings are concatenated, numbers are added.

        Parameters
        ----------
        col1, col2 : str
            Names of the columns to add.
        rename_col : str
            Name of the column for the result; an existing column is overwritten.

        Raises
        ------
        ValueError
            If a column does not exist, or the columns cannot be added.
        """
        missing = [col for col in (col1, col2) if col not in self.columns]
        if missing:
            raise ValueError(
                f"Cannot merge columns '{col1}' and '{col2}': {', '.join(repr(col) for col in missing)} not found."
            )
        try:
            self[rename_col] = self[col1] + self[col2]
        except TypeError as err:
            raise ValueError(
                f"Merge of columns '{col1}' and '{col2}' did not succeed."
            ) from err

    def snap_to_branch(
        self, branches: gpd.GeoDataFrame, snap_method: str, maxdist: float = 5
    ) -> None:
        """Find the nearest branch for each geometry, see `spatial.find_nearest_branch`.

        Fills the columns ``branch_id`` and ``branch_offset``, in place.

        Parameters
        ----------
        branches : gpd.GeoDataFrame
            Branches, with the branch id as index.
        snap_method : str
            ``"overal"``, ``"centroid"``, ``"ends"`` or ``"intersecting"``.
        maxdist : float, optional
            Maximum distance to a branch. Defaults to 5.
        """
        spatial.find_nearest_branch(
            branches=branches, geometries=self, method=snap_method, maxdist=maxdist
        )


class ExtendedDataFrame(pd.DataFrame):
    """DataFrame with required columns.

    The data is replaced in place (see `set_data`), so references to the object, e.g.
    from a HyDAMO object, stay valid.

    Parameters
    ----------
    required_columns : str or list[str], optional
        Columns the data must have. Defaults to None: no required columns.
    *args, **kwargs
        Passed on to ``pd.DataFrame``.
    """

    # _metadata exists at runtime, but pandas-stubs does not declare it
    _metadata = ["required_columns"] + pd.DataFrame._metadata  # type: ignore[attr-defined]

    # args and kwargs are passed on to DataFrame, which pandas also calls with its own arguments
    def __init__(
        self, required_columns: str | list[str] | None = None, *args: Any, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)

        if required_columns is None:
            required_columns = []

        self.required_columns = (
            required_columns[:]
            if isinstance(required_columns, list)
            else [required_columns]
        )

    def delete_all(self) -> None:
        """Remove all rows, in place."""
        if not self.empty:
            self.iloc[:, 0] = np.nan
            # inplace: returning a copy of an ExtendedDataFrame gives a plain DataFrame
            self.dropna(inplace=True)  # noqa: PD002

    def _drop_columns_not_in(self, data: pd.DataFrame) -> None:
        """Remove the columns that *data* doesn't have, in place."""
        stale = [column for column in self.columns if column not in data.columns]
        if stale:
            # inplace: returning a copy loses the Extended class
            self.drop(columns=stale, inplace=True)  # noqa: PD002

    def set_data(self, df: pd.DataFrame, index_col: Hashable | None) -> None:
        """Replace the data with that of a DataFrame, in place.

        Rows and columns that *df* doesn't have are removed.

        Parameters
        ----------
        df : pd.DataFrame
            New data.
        index_col : Hashable or None
            Column to use as index; None keeps the index of ``df``.

        Raises
        ------
        KeyError
            If a required column is missing.
        """
        if not self.empty:
            self.delete_all()
        self._drop_columns_not_in(df)

        # Copy content
        for col, values in df.items():
            self[col] = values.to_numpy()

        if index_col is None:
            self.index = df.index
            self.index.name = df.index.name

        else:
            self.index = df[index_col]
            self.index.name = index_col

        # Check columns and types
        self._check_columns()

    def add_data(self, df: pd.DataFrame) -> None:
        """Append the rows of a DataFrame, in place.

        Parameters
        ----------
        df : pd.DataFrame
            Rows to add.

        Raises
        ------
        KeyError
            If ``df`` has columns that this DataFrame does not have.
        """
        if not np.isin(df.columns, self.columns).all():
            raise KeyError(
                "The new df contains columns that are not present in the current df."
            )

        # Concatenate data
        current = pd.DataFrame(self.values, index=self.index, columns=self.columns)
        newdf = pd.concat([current, df], ignore_index=False, sort=False)

        # Empty current df
        self.delete_all()

        # Add values again
        self.set_data(newdf, index_col=self.index.name)

    def _check_columns(self) -> None:
        """Raise a KeyError if a required column is missing."""
        present_columns = self.columns.tolist()
        for i, column in enumerate(self.required_columns):
            if column not in present_columns:
                raise KeyError(
                    'Column "{}" not found. Got {}, Expected at least {}'.format(
                        column,
                        ", ".join(present_columns),
                        ", ".join(self.required_columns),
                    )
                )

    def read_gpkg_layer(
        self,
        gpkg_path: str | Path,
        layer_name: str,
        column_mapping: dict | None = None,
        index_col: str | None = None,
    ) -> None:
        """Read a GeoPackage table into this object (deprecated).

        Use ``HyDAMO.load_from_gpkg()`` to load DAMO data.
        """
        warnings.warn(
            "read_gpkg_layer() is deprecated and will be removed in a future release. "
            "Use HyDAMO.load_from_gpkg() to load DAMO-formatted GeoPackages.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._read_gpkg_layer(
            gpkg_path=gpkg_path,
            layer_name=layer_name,
            column_mapping=column_mapping,
            index_col=index_col,
        )

    def _read_gpkg_layer(
        self,
        gpkg_path: str | Path,
        layer_name: str,
        column_mapping: dict | None = None,
        index_col: str | None = None,
        fill_from_globalid: str | None = None,
        identity_column: str | None = None,
        # the arguments for geometry layers, which a table ignores
        **kwargs: object,
    ) -> None:
        """Read a GeoPackage layer as a table, without its geometry.

        The column names are made lowercase; the layer name is matched case-insensitively.
        """
        if not Path(gpkg_path).exists():
            raise OSError(f'File not found: "{gpkg_path}"')

        if isinstance(gpkg_path, Path):
            gpkg_path = str(gpkg_path)

        if layer_name.lower() not in map(
            str.lower, gpd.list_layers(gpkg_path).name.tolist()
        ):
            raise ValueError(f'Layer "{layer_name}" does not exist in: "{gpkg_path}"')

        layer = gpd.read_file(gpkg_path, layer=layer_name, engine="pyogrio")
        columns = [col.lower() for col in layer.columns]
        layer.columns = columns
        if "geometry" in layer.columns:
            layer = layer.drop("geometry", axis=1)

        df = layer
        if column_mapping is not None:
            df = _rename_columns(df, column_mapping, layer_name)

        if fill_from_globalid is not None:
            _fill_from_globalid(df, fill_from_globalid, layer_name)

        if identity_column is not None:
            _check_identity(df, identity_column)

        if index_col is not None:
            _make_index_unique(df, index_col)

        # Add data to class GeoDataFrame
        self.set_data(df, index_col=index_col)
