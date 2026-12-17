"""Follow the relations between the HyDAMO tables, and plan cascading drops.

The relations themselves, and the cascade paths, are in the data model
(`hydrolib.dhydamo.core.data_model`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from hydrolib.dhydamo.core.data_model import (
    CASCADE_PATHS,
    OWN_TABLES,
    TABLES,
    Relation,
)

if TYPE_CHECKING:
    from hydrolib.dhydamo.core.hydamo import HyDAMO


class RelationKeyError(KeyError):
    """A key column of a relation is missing.

    The message names the relation, the two tables with their DAMO layers, how they are
    coupled and which column is missing. It is a KeyError, so callers that catch a
    KeyError keep working.
    """

    def __str__(self) -> str:
        """Return the message as is (a KeyError would show its repr)."""
        return str(self.args[0]) if self.args else ""


def damo_layer(table: str, hydamo_version: str | None) -> str | None:
    """Return the DAMO layer of a HyDAMO table, under its name in *hydamo_version*.

    Without a (supported) version, the DAMO 2.2 name of the data model. None for a table
    that doesn't come from DAMO.

    Parameters
    ----------
    table : str
        HyDAMO attribute, e.g. ``"management_device"``.
    hydamo_version : str or None
        DAMO version the data was loaded from (``HyDAMO.source_damo_version``).

    Returns
    -------
    str or None
        The layer, e.g. ``"Afsluitmiddel"`` for the management devices in DAMO 2.5.
    """
    if table not in TABLES:
        return None
    if hydamo_version is not None:
        # imported here: the version steps package imports modules that import this one
        from hydrolib.dhydamo.io.damo_versions.steps import source_layers

        try:
            return source_layers(hydamo_version)[table].layer
        except ValueError:
            pass
    return TABLES[table].layer


def _table_label(table: str, hydamo_version: str | None) -> str:
    """Return a table name with its source, e.g. ``"profile (DAMO 2.2 layer 'ProfielPunt')"``."""
    layer = damo_layer(table, hydamo_version)
    if layer is not None:
        version = f" {hydamo_version}" if hydamo_version else ""
        return f"{table} (DAMO{version} layer '{layer}')"
    if table in OWN_TABLES:
        return f"{table} (HYDROLIB table, not from DAMO)"
    return table


def _missing_key_message(
    relation: Relation,
    from_table: str,
    target_table: str,
    missing_in: str,
    column: str,
    columns: pd.Index,
    hydamo_version: str | None,
) -> str:
    """Explain which column of a relation is missing, and how the relation couples the tables."""
    present = [str(c) for c in columns if c != "geometry"]
    shown = ", ".join(present[:20]) + (", ..." if len(present) > 20 else "")
    child = _table_label(relation.child_table, hydamo_version)
    parent = _table_label(relation.parent_table, hydamo_version)
    return (
        f"Cannot follow relation '{relation.name}' from '{from_table}' to '{target_table}': "
        f"column '{column}' is missing in table '{missing_in}'.\n"
        f"The relation couples {child}, column '{relation.foreign_key}', "
        f"to {parent}, column '{relation.parent_key}': "
        f"each row of '{relation.child_table}' refers to a row of '{relation.parent_table}' "
        f"through {relation.child_table}.{relation.foreign_key} = {relation.parent_table}.{relation.parent_key}.\n"
        f"Columns of '{missing_in}': {shown or '(none)'}.\n"
        f"Check that the layer of '{missing_in}' was loaded with the column '{column}'."
    )


def follow_relation(
    hydamo: HyDAMO,
    relation: Relation,
    from_table: str,
    rows: pd.DataFrame,
) -> tuple[str, pd.DataFrame]:
    """Return rows related to ``rows`` through a direct relation.

    This helper exists because a relation is defined once in foreign-key
    direction (child to parent), but callers may start from either endpoint.
    It selects the correct source and target columns for that direction, so
    callers do not need duplicate forward and reverse relation definitions.

    Matching is performed on relation key columns, not on dataframe indices.
    For example, following ``profile_line`` from ``profile`` matches
    ``profile.profiellijnid`` to ``profile_line.globalid``; following it in
    reverse matches ``profile_line.globalid`` to ``profile.profiellijnid``.

    Parameters
    ----------
    hydamo : HyDAMO
        Object containing the dataframe for the other relation endpoint.
    relation : Relation
        Direct relation to follow.  Its ``foreign_key`` belongs to
        ``child_table`` and its ``parent_key`` belongs to ``parent_table``.
    from_table : str
        Name of the endpoint represented by ``rows``.  It must equal either
        ``relation.child_table`` or ``relation.parent_table``.
    rows : pandas.DataFrame
        Selected rows from ``from_table``.  The relevant relation key must be
        present as a column.  An empty dataframe with that column returns an
        empty dataframe for the other endpoint.

    Returns
    -------
    tuple[str, pandas.DataFrame]
        The name of the other endpoint table and the rows whose relation key
        matches a key value in ``rows``.  The target dataframe's index and
        columns are preserved.

    Raises
    ------
    ValueError
        If ``from_table`` is not an endpoint of ``relation``.
    RelationKeyError
        A KeyError, if the source or target relation key is missing. The message
        names both tables, their DAMO layers and how the relation couples them.
        An empty target table (e.g. a layer that was not loaded) is not an error:
        nothing is related to it, so an empty selection is returned.
    """
    if from_table == relation.child_table:
        target_table = relation.parent_table
        source_key, target_key = relation.foreign_key, relation.parent_key
    elif from_table == relation.parent_table:
        target_table = relation.child_table
        source_key, target_key = relation.parent_key, relation.foreign_key
    else:
        raise ValueError(
            f"Table {from_table!r} is not an endpoint of relation "
            f"{relation.name!r}; expected {relation.child_table!r} or "
            f"{relation.parent_table!r}"
        )

    target = getattr(hydamo, target_table)
    if target.empty:
        # nothing to relate to, also when the empty table lacks the key column
        return target_table, target.iloc[:0]
    for table, frame, key in (
        (from_table, rows, source_key),
        (target_table, target, target_key),
    ):
        if key not in frame.columns:
            raise RelationKeyError(
                _missing_key_message(
                    relation,
                    from_table,
                    target_table,
                    table,
                    key,
                    frame.columns,
                    getattr(hydamo, "source_damo_version", None),
                )
            )

    if from_table == relation.child_table:
        target_rows = relation.parents_of(rows, target)
    else:
        target_rows = relation.children_of(rows, target)
    return target_table, target_rows


def build_cascade_plan(
    hydamo: HyDAMO,
    source_table: str,
    source_index: pd.Index,
) -> dict[str, pd.Index]:
    """Return the configured, bounded cascade plan for selected rows.

    This helper exists to separate deciding *what may be deleted* from the
    subsequent dataframe mutation.  Cascade policy is expressed as explicit
    paths in the data model's ``CASCADE_PATHS``. Each configured path starts from the
    original ``source_index`` and is followed independently. Rows reached
    through the same table are merged by index, and this function never mutates
    a dataframe.

    Parameters
    ----------
    hydamo : HyDAMO
        Object containing the source and related table dataframes.
    source_table : str
        Name of the source dataframe, such as ``"profile"`` or
        ``"pumpstations"``.  Its cascade paths are looked up in
        ``CASCADE_PATHS``.
    source_index : pandas.Index
        Index labels identifying the source rows from which to build the
        plan.

    Returns
    -------
    dict[str, pandas.Index]
        Mapping from each related table name to the unique index labels that
        would be affected.  The source table itself is not included.  A
        table without cascade paths returns an empty dictionary.

    Raises
    ------
    ValueError
        If ``source_table`` is not a HyDAMO table (``TABLES`` or ``OWN_TABLES``),
        e.g. a typo: read as a table without cascade paths, it would let the
        caller drop the source rows and leave their related rows behind.
    """
    if source_table not in TABLES and source_table not in OWN_TABLES:
        raise ValueError(
            f"{source_table!r} is not a HyDAMO table, so its cascade paths are "
            "unknown. Use the table's attribute name, e.g. 'weirs'."
        )
    paths = CASCADE_PATHS.get(source_table, ())
    if not paths:
        return {}

    source = getattr(hydamo, source_table)
    current_source = source.loc[source_index]
    planned: dict[str, pd.Index] = {}

    for path in paths:
        current_table = source_table
        current_rows = current_source

        for relation in path:
            try:
                current_table, current_rows = follow_relation(
                    hydamo, relation, current_table, current_rows
                )
            except RelationKeyError as err:
                raise RelationKeyError(
                    f"{err}\nThis relation is part of the cascade from '{source_table}': "
                    f"{_path_label(source_table, path)}."
                ) from None
            if current_table in planned:
                planned[current_table] = planned[current_table].union(
                    current_rows.index
                )
            else:
                planned[current_table] = current_rows.index.copy()

    return planned


def _path_label(source_table: str, path: tuple[Relation, ...]) -> str:
    """Return a cascade path as the tables it passes, e.g. ``"profile -> profile_line -> profile_group"``."""
    tables = [source_table]
    for relation in path:
        current = tables[-1]
        tables.append(
            relation.parent_table
            if current == relation.child_table
            else relation.child_table
        )
    return " -> ".join(tables)
