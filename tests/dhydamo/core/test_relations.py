from collections.abc import Callable

import pandas as pd
import pytest
from hydrolib.dhydamo.core.data_model import DamoRelations
from hydrolib.dhydamo.core.hydamo import HyDAMO
from hydrolib.dhydamo.core.relations import (
    RelationKeyError,
    build_cascade_plan,
    follow_relation,
)


def _hydamo(**tables: pd.DataFrame) -> HyDAMO:
    """Return a HyDAMO object with only the given tables filled in."""
    hydamo = HyDAMO()
    for name, table in tables.items():
        setattr(hydamo, name, table)
    return hydamo


def _profile_hydamo() -> HyDAMO:
    return _hydamo(
        profile=pd.DataFrame(
            {
                "globalid": ["profile-1", "profile-2"],
                "profiellijnid": ["line-1", "line-2"],
            },
            index=["p1", "p2"],
        ),
        profile_roughness=pd.DataFrame(
            {"profielpuntid": ["profile-1", "profile-2"]},
            index=["roughness-1", "roughness-2"],
        ),
        profile_line=pd.DataFrame(
            {
                "globalid": ["line-1", "line-2"],
                "profielgroepid": ["group-1", "group-2"],
            },
            index=["l1", "l2"],
        ),
        profile_group=pd.DataFrame(
            {"globalid": ["group-1", "group-2"]},
            index=["g1", "g2"],
        ),
    )


def _structure_hydamo() -> HyDAMO:
    return _hydamo(
        weirs=pd.DataFrame({"globalid": ["weir-1", "weir-2"]}, index=["w1", "w2"]),
        opening=pd.DataFrame(
            {
                "globalid": ["opening-1", "opening-2"],
                "stuwid": ["weir-1", "weir-2"],
            },
            index=["o1", "o2"],
        ),
        management_device=pd.DataFrame(
            {
                "kunstwerkopeningid": ["opening-1", None, None],
                "duikersifonhevelid": [None, "culvert-1", None],
            },
            index=["d1", "d2", "d3"],
        ),
        culverts=pd.DataFrame(
            {"globalid": ["culvert-1", "culvert-2"]}, index=["c1", "c2"]
        ),
        pumpstations=pd.DataFrame(
            {"globalid": ["station-1", "station-2"]}, index=["ps1", "ps2"]
        ),
        pumps=pd.DataFrame(
            {
                "globalid": ["pump-1", "pump-2"],
                "gemaalid": ["station-1", "station-2"],
            },
            index=["pump1", "pump2"],
        ),
        management=pd.DataFrame({"pompid": ["pump-1", "pump-2"]}, index=["m1", "m2"]),
    )


def _rr_hydamo() -> HyDAMO:
    return _hydamo(
        catchments=pd.DataFrame(
            {"lateraleknoopid": ["lateral-1", "lateral-2"]},
            index=["catchment1", "catchment2"],
        ),
        laterals=pd.DataFrame(
            {"globalid": ["lateral-1", "lateral-2"]},
            index=["lateral1", "lateral2"],
        ),
        overflows=pd.DataFrame(
            {"codegerelateerdobject": ["sewer-1", "sewer-2"]},
            index=["overflow1", "overflow2"],
        ),
        sewer_areas=pd.DataFrame(
            {"code": ["sewer-1", "sewer-2"]}, index=["sewer1", "sewer2"]
        ),
        greenhouse_laterals=pd.DataFrame(
            {"codegerelateerdobject": ["greenhouse-1", "greenhouse-2"]},
            index=["greenhouse_lateral1", "greenhouse_lateral2"],
        ),
        greenhouse_areas=pd.DataFrame(
            {"code": ["greenhouse-1", "greenhouse-2"]},
            index=["greenhouse1", "greenhouse2"],
        ),
    )


def test_parents_of_selects_rows_referenced_by_children() -> None:
    hydamo = _profile_hydamo()

    parents = DamoRelations.PROFILE_LINE.parents_of(
        hydamo.profile.loc[["p1"]], hydamo.profile_line
    )

    assert parents.index.tolist() == ["l1"]


def test_children_of_selects_rows_referencing_parents() -> None:
    hydamo = _profile_hydamo()

    children = DamoRelations.PROFILE_LINE.children_of(
        hydamo.profile_line.loc[["l2"]], hydamo.profile
    )

    assert children.index.tolist() == ["p2"]


def test_relation_methods_ignore_null_keys() -> None:
    relation = DamoRelations.PROFILE_LINE
    profiles = pd.DataFrame({"profiellijnid": [None]}, index=["profile-without-line"])
    profile_lines = pd.DataFrame({"globalid": [None]}, index=["line-without-id"])

    assert relation.parents_of(profiles, profile_lines).empty
    assert relation.children_of(profile_lines, profiles).empty


@pytest.mark.parametrize(
    ("method", "make_args", "missing_key"),
    [
        (
            "parents_of",
            lambda h: (pd.DataFrame(index=["p1"]), h.profile_line),
            "profiellijnid",
        ),
        (
            "parents_of",
            lambda h: (h.profile.loc[["p1"]], h.profile_line.drop(columns="globalid")),
            "globalid",
        ),
        (
            "children_of",
            lambda h: (pd.DataFrame(index=["l1"]), h.profile),
            "globalid",
        ),
        (
            "children_of",
            lambda h: (
                h.profile_line.loc[["l1"]],
                h.profile.drop(columns="profiellijnid"),
            ),
            "profiellijnid",
        ),
    ],
    ids=[
        "parents-missing-source-key",
        "parents-missing-target-key",
        "children-missing-source-key",
        "children-missing-target-key",
    ],
)
def test_relation_methods_require_source_and_target_keys(
    method: str,
    make_args: Callable[[HyDAMO], tuple[pd.DataFrame, pd.DataFrame]],
    missing_key: str,
) -> None:
    relation_method = getattr(DamoRelations.PROFILE_LINE, method)
    source, target = make_args(_profile_hydamo())

    with pytest.raises(KeyError, match=missing_key):
        relation_method(source, target)


def test_follow_relation_dispatches_in_both_directions() -> None:
    hydamo = _profile_hydamo()
    relation = DamoRelations.PROFILE_LINE

    target_table, target_rows = follow_relation(
        hydamo, relation, "profile", hydamo.profile.loc[["p1"]]
    )
    assert target_table == "profile_line"
    assert target_rows.index.tolist() == ["l1"]

    target_table, target_rows = follow_relation(
        hydamo, relation, "profile_line", hydamo.profile_line.loc[["l2"]]
    )
    assert target_table == "profile"
    assert target_rows.index.tolist() == ["p2"]


def test_follow_relation_supports_empty_rows() -> None:
    hydamo = _profile_hydamo()

    target_table, target_rows = follow_relation(
        hydamo,
        DamoRelations.PROFILE_LINE,
        "profile",
        hydamo.profile.iloc[0:0],
    )

    assert target_table == "profile_line"
    assert target_rows.empty
    assert target_rows.columns.tolist() == hydamo.profile_line.columns.tolist()


def test_follow_relation_rejects_unrelated_source_table() -> None:
    hydamo = _profile_hydamo()

    with pytest.raises(ValueError, match="not an endpoint"):
        follow_relation(
            hydamo,
            DamoRelations.PROFILE_LINE,
            "branches",
            hydamo.profile,
        )


@pytest.mark.parametrize(
    ("missing_in", "column"),
    [
        ("profile_roughness", "profielpuntid"),  # the key of the target table
        ("profile", "globalid"),  # the key of the source rows
    ],
    ids=["target-key", "source-key"],
)
def test_follow_relation_explains_a_missing_key(missing_in: str, column: str) -> None:
    hydamo = _profile_hydamo()
    table = getattr(hydamo, missing_in)
    setattr(hydamo, missing_in, table.drop(columns=column).assign(other=1))

    with pytest.raises(RelationKeyError) as err:
        follow_relation(
            hydamo, DamoRelations.PROFILE_ROUGHNESS, "profile", hydamo.profile
        )

    message = str(err.value)
    assert isinstance(err.value, KeyError)
    assert f"column '{column}' is missing in table '{missing_in}'" in message
    # which tables, layers and columns the relation couples
    assert (
        "profile_roughness (DAMO layer 'RuwheidProfiel'), column 'profielpuntid'"
        in message
    )
    assert "profile (DAMO layer 'ProfielPunt'), column 'globalid'" in message
    assert f"Columns of '{missing_in}':" in message
    assert "other" in message


def test_follow_relation_to_an_empty_table_returns_no_rows() -> None:
    # an empty table, e.g. a layer that was not loaded (as on a new HyDAMO), has
    # nothing to relate to, also without the key column
    hydamo = _profile_hydamo()
    hydamo.profile_roughness = HyDAMO().profile_roughness

    target_table, target_rows = follow_relation(
        hydamo, DamoRelations.PROFILE_ROUGHNESS, "profile", hydamo.profile
    )

    assert target_table == "profile_roughness"
    assert target_rows.empty


def test_build_cascade_plan_names_the_cascade_path_of_a_missing_key() -> None:
    hydamo = _profile_hydamo()
    hydamo.profile_line = hydamo.profile_line.drop(columns="profielgroepid")

    with pytest.raises(
        RelationKeyError,
        match="column 'profielgroepid' is missing in table 'profile_line'",
    ) as err:
        build_cascade_plan(hydamo, "profile", pd.Index(["p1"]))

    assert "cascade from 'profile': profile -> profile_line -> profile_group" in str(
        err.value
    )


def test_build_cascade_plan_follows_profile_paths() -> None:
    hydamo = _profile_hydamo()

    plan = build_cascade_plan(hydamo, "profile", pd.Index(["p1", "p2"]))

    assert {table: index.tolist() for table, index in plan.items()} == {
        "profile_roughness": ["roughness-1", "roughness-2"],
        "profile_line": ["l1", "l2"],
        "profile_group": ["g1", "g2"],
    }


def test_build_cascade_plan_follows_profile_line_paths_in_reverse() -> None:
    hydamo = _profile_hydamo()

    plan = build_cascade_plan(hydamo, "profile_line", pd.Index(["l2"]))

    assert {table: index.tolist() for table, index in plan.items()} == {
        "profile_group": ["g2"],
        "profile": ["p2"],
        "profile_roughness": ["roughness-2"],
    }


@pytest.mark.parametrize(
    ("source_table", "source_index", "expected"),
    [
        (
            "weirs",
            "w1",
            {"opening": ["o1"], "management_device": ["d1"]},
        ),
        ("culverts", "c1", {"management_device": ["d2"]}),
        (
            "pumpstations",
            "ps1",
            {"pumps": ["pump1"], "management": ["m1"]},
        ),
    ],
)
def test_build_cascade_plan_follows_structure_paths(
    source_table: str, source_index: str, expected: dict[str, list[str]]
) -> None:
    plan = build_cascade_plan(
        _structure_hydamo(), source_table, pd.Index([source_index])
    )

    assert {table: index.tolist() for table, index in plan.items()} == expected


@pytest.mark.parametrize(
    ("source_table", "source_index", "expected"),
    [
        ("catchments", "catchment1", {"laterals": ["lateral1"]}),
        ("laterals", "lateral1", {"catchments": ["catchment1"]}),
        ("overflows", "overflow1", {"sewer_areas": ["sewer1"]}),
        ("sewer_areas", "sewer1", {"overflows": ["overflow1"]}),
        (
            "greenhouse_laterals",
            "greenhouse_lateral1",
            {"greenhouse_areas": ["greenhouse1"]},
        ),
        (
            "greenhouse_areas",
            "greenhouse1",
            {"greenhouse_laterals": ["greenhouse_lateral1"]},
        ),
    ],
)
def test_build_cascade_plan_follows_rr_paths_in_both_directions(
    source_table: str, source_index: str, expected: dict[str, list[str]]
) -> None:
    plan = build_cascade_plan(_rr_hydamo(), source_table, pd.Index([source_index]))

    assert {table: index.tolist() for table, index in plan.items()} == expected


def test_build_cascade_plan_returns_empty_for_unconfigured_source() -> None:
    hydamo = _hydamo(branches=pd.DataFrame(index=["branch-1"]))

    assert build_cascade_plan(hydamo, "branches", pd.Index(["branch-1"])) == {}


@pytest.mark.parametrize("source_table", ["WEIRS", "weir"])
def test_build_cascade_plan_rejects_a_table_hydamo_does_not_have(
    source_table: str,
) -> None:
    # A typo must not read as "a table without cascade paths": the caller would
    # then drop the source rows and leave their related rows behind.
    with pytest.raises(ValueError, match=f"'{source_table}'"):
        build_cascade_plan(_structure_hydamo(), source_table, pd.Index(["w1"]))


def test_missing_key_message_names_the_layer_of_the_loaded_damo_version() -> None:
    # management devices come from Regelmiddel in DAMO 2.2 and from Afsluitmiddel in 2.5
    hydamo = _structure_hydamo()
    hydamo.source_damo_version = "2.5"
    hydamo.management_device = hydamo.management_device.drop(
        columns="kunstwerkopeningid"
    )

    with pytest.raises(RelationKeyError) as err:
        follow_relation(
            hydamo,
            DamoRelations.MANAGEMENT_DEVICE_OPENING,
            "opening",
            hydamo.opening,
        )

    assert "management_device (DAMO 2.5 layer 'Afsluitmiddel')" in str(err.value)
