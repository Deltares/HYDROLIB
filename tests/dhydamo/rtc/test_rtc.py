import copy
import functools
import logging
import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from hydrolib.core.dflowfm.mdu.models import FMModel
from hydrolib.dhydamo.core.drtc import ComplexControllers, DRTCModel
from hydrolib.dhydamo.core.hydamo import HyDAMO
from hydrolib.dhydamo.io.common import ExtendedDataFrame, ExtendedGeoDataFrame
from hydrolib.dhydamo.io.dimrwriter import DIMRWriter
from netCDF4 import Dataset, chartostring
from pydantic import ValidationError
from shapely.geometry import LineString, Point

from tests.dhydamo.io.test_to_hydrolibcore import setup_model

# repository root, so the tests do not depend on the working directory
REPOSITORY = Path(__file__).resolve().parents[3]
RTC_STATE = REPOSITORY / "hydrolib" / "sample_data" / "data" / "rtc_state"
REFERENCE_HIS = (
    REPOSITORY / "tests" / "reference_model" / "dflowfm" / "output" / "DFM_his.nc"
)


@functools.cache
def _build_full_model() -> tuple[HyDAMO, FMModel]:
    return setup_model(full_test=True)


def _full_model() -> tuple[HyDAMO, FMModel]:
    """Build the full test model once per session and return a fresh copy of hydamo.

    Building the model (mainly the 2D mesh) takes ~20s, so it is cached. Tests mutate
    hydamo (adding observation points, dropping structures), so each gets a deep copy.
    fm is only read by the RTC code and holds a MeshKernel instance that cannot be
    deep-copied, so it is shared.
    """
    hydamo, fm = _build_full_model()
    return copy.deepcopy(hydamo), fm


def _add_default_simple_control(
    data_path: Path, hydamo: HyDAMO, drtcmodel: DRTCModel
) -> None:
    pid_settings = {}
    pid_settings["global"] = {
        "ki": -0.05,
        "kp": -0.03,
        "kd": 0.0,
        "maxspeed": 0.00033,
    }

    if not hydamo.management.typecontroller.empty:
        timeseries = pd.read_csv(data_path / "timecontrollers.csv")
        timeseries.index = timeseries.Time

        pid_settings["S_98740_3"] = {
            "ki": -0.03,
            "kp": -0.0,
            "kd": 0.0,
            "maxspeed": 0.00033,
        }
        # These weirs observe the water level upstream. Too high a level gives a
        # negative error, and they must lower their crest, so their gains are
        # positive, unlike the global ones.
        for structure_id in ("BV_152054", "S_98635"):
            pid_settings[structure_id] = {
                "ki": 0.05,
                "kp": 0.03,
                "kd": 0.0,
                "maxspeed": 0.00033,
            }

        drtcmodel.from_hydamo(pid_settings=pid_settings, timeseries=timeseries)

    # pid controller to weir
    drtcmodel.add_pid_controller(
        structure_id="S_96544",
        steering_variable="Crest level (s)",
        target_variable="Water level (op)",
        setpoint=18.2,
        observation_location="ObsS_96544",
        lower_bound=18.0,
        upper_bound=18.4,
        ki=0.001,
        kp=0.0,
        kd=0,
        max_speed=0.00033,
        interpolation_option="LINEAR",
        extrapolation_option="BLOCK",
    )

    # time controller to weir
    drtcmodel.add_time_controller(
        structure_id="S_96548",
        steering_variable="Crest level (s)",
        data=timeseries.iloc[:, 1],
    )

    # interval controller to orifice
    drtcmodel.add_interval_controller(
        structure_id="orifice_test",
        observation_location="ObsO_test",
        steering_variable="Gate lower edge level (s)",
        target_variable="Discharge (op)",
        setpoint=13.2,
        setting_below=12.8,
        setting_above=13.4,
        max_speed=0.00033,
        deadband=0.1,
        interpolation_option="LINEAR",
        extrapolation_option="BLOCK",
    )

    # pid controller to culvert valve


def _setup_rtc_model(
    hydamo: HyDAMO | None = None,
    fm: FMModel | None = None,
    output_path: Path | None = None,
) -> DRTCModel:
    data_path = Path("hydrolib/sample_data/data").resolve()
    assert data_path.exists()

    if output_path is None:
        output_path = Path("hydrolib/sample_data/model").resolve()

    if hydamo is None:
        hydamo, fm = _full_model()
    assert fm is not None

    drtcmodel = DRTCModel(
        hydamo,
        fm,
        output_path=output_path,
        complex_controllers_folder=data_path / "complex_controllers_1",
        id_limit_complex_controllers=["S_96684", "ObsS_96684"],
        rtc_timestep=60.0,
    )
    _add_default_simple_control(data_path, hydamo, drtcmodel)

    return drtcmodel


def test_setup_rtc_model(caplog: pytest.LogCaptureFixture) -> None:
    rtcd = _setup_rtc_model()
    with caplog.at_level(logging.WARNING, logger="hydrolib.dhydamo.core.drtc"):
        rtcd.write_xml_v1()
    # every PID and interval controller has its observation point in the model
    assert not [m for m in caplog.messages if "hydamo.observationpoints" in m]
    # including the PID controller uwr_pid of universal weir S_98635
    assert len(rtcd.pid_controllers) == 7
    assert rtcd.pid_controllers["S_98635"]["steering_variable"] == "Crest level (s)"
    assert len(rtcd.time_controllers) == 2
    assert len(rtcd.interval_controllers) == 1
    assert rtcd.cc_ids is not None
    assert len(rtcd.cc_ids) == 2
    assert len(rtcd.all_controllers) == 10


def test_setup_rtc_model_pid_gains_steer_towards_setpoint() -> None:
    # D-RTC's error is the setpoint minus the water level, so it is negative when the
    # water is too high. A weir then lowers its crest to drain an upstream observation
    # point (positive gains) and raises it to hold back water from a downstream one
    # (negative gains). An orifice or culvert then opens (negative gains).
    expected_sign = {
        "BV_152054": 1,  # weir, observation point upstream
        "S_98635": 1,  # universal weir, upstream
        "S_96544": 1,  # weir, upstream
        "S_98740_3": -1,  # weir, 9 branches downstream
        "S_98740_4": -1,  # weir, 9 branches downstream
        "S_97470": -1,  # orifice, upstream
        "D_20800": -1,  # culvert, upstream
    }
    rtcd = _setup_rtc_model()
    # a new controller needs its own entry, so its sign is checked as well
    assert set(rtcd.pid_controllers) == set(expected_sign)
    wrong = []
    for structure_id, pid in rtcd.pid_controllers.items():
        for gain in ("ki", "kp", "kd"):
            if expected_sign[structure_id] * pid[gain] < 0:
                wrong.append(f"{structure_id} {gain}={pid[gain]}")
    assert not wrong


def test_complex_controller_already_present(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="hydrolib.dhydamo.core.drtc"):
        rtcd = _setup_rtc_model()
        rtcd.add_time_controller(
            structure_id="S_96684",
            steering_variable="Crest level (s)",
            data=pd.Series(np.zeros(10)),
        )
        rtcd.write_xml_v1()

    expected_msg = "RtcToolsConfig.xml: Skipped writing Time control for S_96684, complex controller already present"
    assert expected_msg in caplog.messages

    assert len(rtcd.pid_controllers) == 7  # including uwr_pid of universal weir S_98635
    assert len(rtcd.time_controllers) == 3
    assert len(rtcd.interval_controllers) == 1
    assert rtcd.cc_ids is not None
    assert len(rtcd.cc_ids) == 2
    assert len(rtcd.all_controllers) == 10


def test_complex_controller_multiple_folders() -> None:
    data_path = Path("hydrolib/sample_data/data").resolve()
    assert data_path.exists()

    output_path = Path("hydrolib/sample_data/model").resolve()
    hydamo, fm = _full_model()

    id_limit_complex_controllers = ["S_96684", "ObsS_96684", "ObsS_96789"]

    rtcd1 = DRTCModel(
        hydamo,
        fm,
        output_path=output_path,
        complex_controllers_folder=data_path / "complex_controllers_1",
        id_limit_complex_controllers=id_limit_complex_controllers,
        rtc_timestep=60.0,
    )
    rtcd2 = DRTCModel(
        hydamo,
        fm,
        output_path=output_path,
        complex_controllers_folder=data_path / "complex_controllers_2",
        id_limit_complex_controllers=id_limit_complex_controllers,
        rtc_timestep=60.0,
    )

    rtcd = DRTCModel(
        hydamo,
        fm,
        output_path=output_path,
        complex_controllers_folder=[
            data_path / "complex_controllers_1",
            data_path / "complex_controllers_2",
        ],
        id_limit_complex_controllers=id_limit_complex_controllers,
        rtc_timestep=60.0,
    )

    assert rtcd.complex_controllers is not None
    assert rtcd1.complex_controllers is not None
    assert rtcd2.complex_controllers is not None
    assert len(rtcd.complex_controllers["dimr_config"]) == 1
    for key in (
        "dataconfig_import",
        "dataconfig_export",
        "toolsconfig_rules",
        "toolsconfig_triggers",
        "timeseries",
        "state",
    ):
        assert len(rtcd1.complex_controllers[key]) + len(
            rtcd2.complex_controllers[key]
        ) == len(rtcd.complex_controllers[key])


def test_complex_controller_multiple_folders_dimr_merged() -> None:
    data_path = Path("hydrolib/sample_data/data").resolve()
    assert data_path.exists()

    output_path = Path("hydrolib/sample_data/model").resolve()
    hydamo, fm = _full_model()

    rtcd = DRTCModel(
        hydamo,
        fm,
        output_path=output_path,
        complex_controllers_folder=[
            data_path / "complex_controllers_1",
            data_path / "complex_controllers_2",
        ],
        id_limit_complex_controllers=["S_96684", "S_96789", "ObsS_96684", "ObsS_96789"],
        rtc_timestep=60.0,
    )
    assert rtcd.complex_controllers is not None
    root = rtcd.complex_controllers["dimr_config"][0]
    targets = {
        el.text
        for el in root.findall(
            ".//{*}coupler[@name='rtc_to_flow']/{*}item/{*}targetName"
        )
    }
    assert "weirs/S_96684/crestLevel" in targets
    assert "weirs/S_96789/crestLevel" in targets


def test_dimrwriter_deduplicates_coupler_items() -> None:
    data_path = Path("hydrolib/sample_data/data").resolve()
    assert data_path.exists()

    output_path = Path("hydrolib/sample_data/model").resolve()
    hydamo, fm = _full_model()

    rtcd = DRTCModel(
        hydamo,
        fm,
        output_path=output_path,
        complex_controllers_folder=[
            data_path / "complex_controllers_1",
            data_path / "complex_controllers_2",
        ],
        id_limit_complex_controllers=["S_96684", "ObsS_96684", "ObsS_96789"],
        rtc_timestep=60.0,
    )
    _add_default_simple_control(data_path, hydamo, rtcd)
    rtcd.write_xml_v1()

    dimrwriter = DIMRWriter(output_path=output_path)
    dimrwriter.write_dimrconfig(fm, rtc_model=rtcd)

    root = ET.parse(output_path / "dimr_config.xml").getroot()
    flow_to_rtc_pairs = []
    for coupler_name in ("flow_to_rtc", "rtc_to_flow"):
        pairs = []
        for item in root.findall(f".//{{*}}coupler[@name='{coupler_name}']/{{*}}item"):
            source = item.find("./{*}sourceName")
            target = item.find("./{*}targetName")
            if source is None or target is None:
                continue
            pairs.append((source.text, target.text))
        if coupler_name == "flow_to_rtc":
            flow_to_rtc_pairs = pairs

        assert len(pairs) == len(set(pairs))

    assert (
        "observations/ObsO_test/discharge",
        "[Input]ObsO_test/Discharge (op)",
    ) in flow_to_rtc_pairs


def test_dimrwriter_flow_to_rtc_components_for_complex_only() -> None:
    data_path = Path("hydrolib/sample_data/data").resolve()
    assert data_path.exists()

    output_path = Path("hydrolib/sample_data/model").resolve()
    hydamo, fm = _full_model()

    rtcd = DRTCModel(
        hydamo,
        fm,
        output_path=output_path,
        complex_controllers_folder=data_path / "complex_controllers_1",
        id_limit_complex_controllers=["S_96684", "ObsS_96684"],
        rtc_timestep=60.0,
    )
    rtcd.write_xml_v1()

    dimrwriter = DIMRWriter(output_path=output_path)
    dimrwriter.write_dimrconfig(fm, rtc_model=rtcd)

    root = ET.parse(output_path / "dimr_config.xml").getroot()
    # the full coupler block (with source/targetComponent) is a direct child of root
    coupler = root.find("./{*}coupler[@name='flow_to_rtc']")
    assert coupler is not None

    source_component = coupler.find("./{*}sourceComponent")
    target_component = coupler.find("./{*}targetComponent")
    assert source_component is not None
    assert target_component is not None
    assert source_component.text == "DFM"
    assert target_component.text == "Real_Time_Control"

    # the control block must reference flow_to_rtc too, otherwise DIMR never
    # invokes the coupler even though it's defined below
    control_coupler = root.find(
        "./{*}control/{*}parallel/{*}startGroup/{*}coupler[@name='flow_to_rtc']"
    )
    assert control_coupler is not None


def test_drtc_deduplicates_complex_fragments() -> None:
    data_path = Path("hydrolib/sample_data/data").resolve()
    assert data_path.exists()

    output_path = Path("hydrolib/sample_data/model").resolve()
    hydamo, fm = _full_model()

    rtcd = DRTCModel(
        hydamo,
        fm,
        output_path=output_path,
        complex_controllers_folder=[
            data_path / "complex_controllers_1",
            data_path / "complex_controllers_2",
        ],
        id_limit_complex_controllers=["S_96684", "S_96789", "ObsS_96684"],
        rtc_timestep=60.0,
    )
    _add_default_simple_control(data_path, hydamo, rtcd)

    # Inject duplicate complex snippets explicitly.
    assert rtcd.complex_controllers is not None
    rtcd.complex_controllers["dataconfig_import"].append(
        rtcd.complex_controllers["dataconfig_import"][0]
    )
    rtcd.complex_controllers["dataconfig_export"].append(
        rtcd.complex_controllers["dataconfig_export"][0]
    )
    rtcd.complex_controllers["timeseries"].append(
        rtcd.complex_controllers["timeseries"][0]
    )
    rtcd.complex_controllers["state"].append(rtcd.complex_controllers["state"][0])

    rtcd.write_xml_v1()

    rtc_data_root = ET.parse(output_path / "rtc" / "rtcDataConfig.xml").getroot()
    dataconfig_ids = [
        el.attrib["id"]
        for el in rtc_data_root.findall(".//{*}timeSeries")
        if "id" in el.attrib
    ]
    assert len(dataconfig_ids) == len(set(dataconfig_ids))

    ts_root = ET.parse(output_path / "rtc" / "timeseries_import.xml").getroot()
    ts_keys = []
    for series in ts_root.findall("./{*}series"):
        location = series.find("./{*}header/{*}locationId")
        parameter = series.find("./{*}header/{*}parameterId")
        if location is None or parameter is None:
            continue
        ts_keys.append(f"{location.text}|{parameter.text}")
    assert len(ts_keys) == len(set(ts_keys))

    state_root = ET.parse(output_path / "rtc" / "state_import.xml").getroot()
    state_ids = [
        leaf.attrib["id"]
        for leaf in state_root.findall(".//{*}treeVectorLeaf")
        if "id" in leaf.attrib
    ]
    assert len(state_ids) == len(set(state_ids))


def _build_fourtypes_rtc(
    caplog: pytest.LogCaptureFixture, folder: str, id_limit: list[str]
) -> DRTCModel:
    """Build an RTC model with the four observation points of the complex-controller fixtures.

    Then add the default simple control and write the XML files.
    """
    data_path = Path("hydrolib/sample_data/data").resolve()
    assert data_path.exists()
    output_path = Path("hydrolib/sample_data/model").resolve()
    hydamo, fm = _full_model()

    hydamo.observationpoints.add_points(
        [
            Point(200064, 395087),
            Point(200775, 395209),
            Point(201585, 395162),
            Point(199877, 393954),
        ],
        ["ObsS_98143", "ObsS_96840", "ObsS_96547", "ObsS_96789"],
        locationTypes=["1d"] * 4,
        snap_distance=10.0,
    )

    with caplog.at_level(logging.INFO, logger="hydrolib.dhydamo.core.drtc"):
        rtcd = DRTCModel(
            hydamo,
            fm,
            output_path=output_path,
            complex_controllers_folder=data_path / folder,
            id_limit_complex_controllers=id_limit,
            rtc_timestep=60.0,
        )
        _add_default_simple_control(data_path, hydamo, rtcd)
        rtcd.write_xml_v1()
    return rtcd


def test_complex_controller_fourtypes(caplog: pytest.LogCaptureFixture) -> None:
    rtcd = _build_fourtypes_rtc(
        caplog,
        "complex_controllers_4types",
        ["S_98143", "S_96789", "S_96547", "S_96840"],
    )

    check_msg = "RtcToolsConfig.xml: Skipped writing Time control for S_96840, complex controller already present"
    assert check_msg in caplog.messages

    assert len(rtcd.pid_controllers) == 7  # including uwr_pid of universal weir S_98635
    assert len(rtcd.time_controllers) == 2
    assert len(rtcd.interval_controllers) == 1
    assert rtcd.cc_ids is not None
    assert len(rtcd.cc_ids) == 6
    assert len(rtcd.all_controllers) == 9


def test_complex_controller_fourtypes_limit(caplog: pytest.LogCaptureFixture) -> None:
    rtcd = _build_fourtypes_rtc(
        caplog,
        "complex_controllers_4types",
        ["S_98143", "S_96789", "S_96547"],  # removed "S_96840"
    )

    check_msg1 = "dimr_config.xml: Skipped rtc_to_flow element with 'targetName' 'weirs/S_96840/crestLevel': excluded by id_limit_complex_controllers."
    check_msg2 = "rtcDataConfig.xml: Skipped exportSeries item for elementId 'S_96840': excluded by id_limit_complex_controllers."
    check_msg3 = "rtcToolsConfig.xml: Skipped rule element '[TimeRule]reuseObsPoint/Time Rule': excluded by id_limit_complex_controllers."
    assert check_msg1 in caplog.messages
    assert check_msg2 in caplog.messages
    assert check_msg3 in caplog.messages

    assert len(rtcd.pid_controllers) == 7  # including uwr_pid of universal weir S_98635
    assert len(rtcd.time_controllers) == 2
    assert len(rtcd.interval_controllers) == 1
    assert rtcd.cc_ids is not None
    assert len(rtcd.cc_ids) == 6
    assert len(rtcd.all_controllers) == 10


def test_complex_controller_filters_dimr_items_missing_from_hydamo(
    caplog: pytest.LogCaptureFixture,
) -> None:
    data_path = Path("hydrolib/sample_data/data").resolve()
    assert data_path.exists()
    output_path = Path("hydrolib/sample_data/model").resolve()
    hydamo, fm = _full_model()

    # Reuse an existing complex-controller fixture, but make one referenced
    # structure invalid by removing it from the in-memory HyDAMO model. This
    # reproduces cases where user-supplied RTC XML still contains an old/foreign
    # structure id, such as a DIMR target that is no longer present in HyDAMO.
    missing_structure_id = "S_96840"
    hydamo.structures.rweirs_df = hydamo.structures.rweirs_df[
        hydamo.structures.rweirs_df.id != missing_structure_id
    ]
    hydamo.structures.uweirs_df = hydamo.structures.uweirs_df[
        hydamo.structures.uweirs_df.id != missing_structure_id
    ]

    hydamo.observationpoints.add_points(
        [Point(200064, 395087), Point(199996, 393899), Point(199877, 393954)],
        ["ObsS_98143", "ObsS_96789", "ObsS_96547"],
        locationTypes=["1d", "1d", "1d"],
        snap_distance=10.0,
    )

    # Keep the missing id in the whitelist deliberately. The bug is not that it
    # is disallowed by configuration; the bug is that it is referenced by complex
    # RTC XML but fails HyDAMO validation and must therefore be removed everywhere.
    with caplog.at_level(logging.INFO, logger="hydrolib.dhydamo.core.drtc"):
        rtcd = DRTCModel(
            hydamo,
            fm,
            output_path=output_path,
            complex_controllers_folder=data_path / "complex_controllers_4types",
            id_limit_complex_controllers=[
                "S_98143",
                "S_96789",
                "S_96547",
                missing_structure_id,
            ],
            rtc_timestep=60.0,
        )

    check_msg = (
        "dimr_config.xml: Skipped rtc_to_flow element with 'targetName' "
        "'weirs/S_96840/crestLevel': "
        "referenced by complex-controller XML but missing from HyDAMO."
    )
    assert check_msg in caplog.messages
    assert rtcd.complex_controllers is not None

    # rtcDataConfig.xml filtering already used validated complex-controller ids,
    # so the invalid structure disappeared there. This assertion documents that
    # baseline and makes the DIMR assertion below compare like with like.
    assert all(
        f"<elementId>{missing_structure_id}</elementId>" not in xml_text
        for xml_text in rtcd.complex_controllers["dataconfig_export"]
    )

    # DIMR filtering must make the same decision. A referenced-but-invalid
    # complex-controller id must not survive as an rtc_to_flow coupling target,
    # otherwise DIMR can reference an RTC output that no RTC XML defines.
    dimr_root = rtcd.complex_controllers["dimr_config"][0]
    dimr_targets = {
        el.text
        for el in dimr_root.findall(
            ".//{*}coupler[@name='rtc_to_flow']/{*}item/{*}targetName"
        )
    }
    assert f"weirs/{missing_structure_id}/crestLevel" not in dimr_targets


def test_complex_controller_logs_items_not_referenced_by_dimr(
    caplog: pytest.LogCaptureFixture,
) -> None:
    data_path = Path("hydrolib/sample_data/data").resolve()
    assert data_path.exists()
    output_path = Path("hydrolib/sample_data/model").resolve()
    hydamo, fm = _full_model()

    rtcd = DRTCModel(
        hydamo,
        fm,
        output_path=output_path,
        complex_controllers_folder=data_path / "complex_controllers_1",
        id_limit_complex_controllers=["S_96684", "S_96544"],
        rtc_timestep=60.0,
    )

    # Reuse the complex_controllers_1 fixture, whose dimr_config.xml references
    # only S_96684. Inject one extra RTC data fragment for a valid HyDAMO weir
    # that is not part of those DIMR-discovered complex-controller references.
    # This exercises the reason before the whitelist decision is reached.
    root = ET.fromstring(
        """
        <rtcDataConfig xmlns="http://www.wldelft.nl/fews">
          <exportSeries>
            <timeSeries id="[Output]S_96544/Crest level (s)">
            <OpenMIExchangeItem>
                <elementId>S_96544</elementId>
                <quantityId>Crest level (s)</quantityId>
                <unit>m</unit>
            </OpenMIExchangeItem>
            </timeSeries>
          </exportSeries>
        </rtcDataConfig>
        """
    )

    with caplog.at_level(logging.INFO, logger="hydrolib.dhydamo.core.drtc"):
        savedict: ComplexControllers = {
            "dataconfig_import": [],
            "dataconfig_export": [],
            "toolsconfig_rules": [],
            "toolsconfig_triggers": [],
            "timeseries": [],
            "state": [],
            "dimr_config": [],
        }
        rtcd._parse_cc_rtc_dataconfig(root, savedict)

    check_msg = (
        "rtcDataConfig.xml: Skipped exportSeries item for elementId 'S_96544': "
        "not part of complex-controller references in dimr_config.xml."
    )
    assert check_msg in caplog.messages
    assert savedict["dataconfig_export"] == []


def test_complex_controller_wrong(caplog: pytest.LogCaptureFixture) -> None:
    _build_fourtypes_rtc(
        caplog,
        "complex_controllers_fout",
        ["S_98143", "S_96789", "S_96547", "S_96840"],
    )

    check_msg1 = "dimr_config.xml: Skipped rtc_to_flow element with 'targetName' 'weirs/S_96548/crestLevel': excluded by id_limit_complex_controllers."
    check_msg2 = "rtcDataConfig.xml: Skipped exportSeries item for elementId 'S_96548': excluded by id_limit_complex_controllers."
    check_msg3 = "rtcToolsConfig.xml: Skipped rule element '[PID]PIDfout/PID Rule': excluded by id_limit_complex_controllers."
    check_msg4 = "RtcToolsConfig.xml: Skipped writing Time control for S_96840, complex controller already present"

    assert check_msg1 in caplog.messages
    assert check_msg2 in caplog.messages
    assert check_msg3 in caplog.messages
    assert check_msg4 in caplog.messages


def test_state_from_file(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    state_path = RTC_STATE
    rtcd = _setup_rtc_model(output_path=tmp_path)
    with caplog.at_level(logging.WARNING, logger="hydrolib.dhydamo.core.drtc"):
        rtcd.set_state_from_file(state_path)
        rtcd.write_xml_v1()

    state = DRTCModel._read_state_leaves(tmp_path / "rtc" / "state_import.xml")
    exported = DRTCModel._read_state_leaves(state_path / "state_export.xml")
    valid_ids = rtcd._dataconfig_ids()
    assert valid_ids is not None

    # all exported items that are part of this RTC model are copied, the others are skipped
    copied = {key: value for key, value in exported.items() if key in valid_ids}
    assert len(copied) > 0
    assert all(state[key] == value for key, value in copied.items())
    assert all(key in valid_ids for key in state)
    assert any(
        "not part of this RTC model and are skipped" in msg for msg in caplog.messages
    )
    # the state is valid for the end of the earlier run, which differs from the start of this model
    assert any(
        "The RTC state is valid for 2016-06-03" in msg for msg in caplog.messages
    )


def test_set_initial_state(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rtcd = _setup_rtc_model(output_path=tmp_path)
    structure_id = next(iter(rtcd.pid_controllers))
    with caplog.at_level(logging.WARNING, logger="hydrolib.dhydamo.core.drtc"):
        rtcd.set_initial_state({structure_id: 12.34, "not_a_structure": 1.0})
        rtcd.write_xml_v1()

    state = DRTCModel._read_state_leaves(tmp_path / "rtc" / "state_import.xml")
    steering_variable = rtcd.pid_controllers[structure_id]["steering_variable"]
    assert state[f"[Output]{structure_id}/{steering_variable}"] == "12.34"
    assert any(
        "no controlled structure not_a_structure" in msg for msg in caplog.messages
    )


def test_initial_pid_setting_written_to_state(tmp_path: Path) -> None:
    # the start value of each PID controller ends up in state_import.xml; the value itself is tested with fixed
    # numbers in test_initial_pid_setting_crest_level
    rtcd = _setup_rtc_model(output_path=tmp_path)
    rtcd.write_xml_v1()
    state = DRTCModel._read_state_leaves(tmp_path / "rtc" / "state_import.xml")

    checked = 0
    for structure_id, controller in rtcd.pid_controllers.items():
        leaf_id = f"[Output]{structure_id}/{controller['steering_variable']}"
        if leaf_id not in state:
            continue  # replaced by a complex controller
        assert float(state[leaf_id]) == rtcd._initial_pid_setting(
            structure_id, controller
        )
        checked += 1
    assert checked > 0


def test_state_from_modelrun(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rtcd = _setup_rtc_model(output_path=tmp_path)
    his_path = REFERENCE_HIS
    with caplog.at_level(logging.INFO):
        values = rtcd.set_state_from_modelrun(his_path, time="2016-06-02 12:00")
    assert values
    assert rtcd.initial_state == values

    # compare one weir with the his-file at the same time step
    with Dataset(his_path) as his:
        index = int(np.argmin(np.abs(his["time"][:] - 36 * 3600)))
        names = [n.strip() for n in chartostring(his["weirgen_name"][:])]
        weir = next(sid for sid in values if sid in names)
        assert values[weir] == float(
            his["weirgen_crest_level"][index, names.index(weir)]
        )

    rtcd.write_xml_v1()
    state = DRTCModel._read_state_leaves(tmp_path / "rtc" / "state_import.xml")
    controller = {
        **rtcd.time_controllers,
        **rtcd.interval_controllers,
        **rtcd.pid_controllers,
    }[weir]
    assert (
        float(state[f"[Output]{weir}/{controller['steering_variable']}"])
        == values[weir]
    )


def test_state_from_modelrun_time_options(tmp_path: Path) -> None:
    rtcd = _setup_rtc_model(output_path=tmp_path)
    his_path = REFERENCE_HIS
    # without a time, the last time step is used
    last = rtcd.set_state_from_modelrun(his_path)
    assert last == rtcd.set_state_from_modelrun(his_path, netcdf_index=-1)
    with pytest.raises(ValueError, match="either time or netcdf_index, not both"):
        rtcd.set_state_from_modelrun(his_path, time="2016-06-02", netcdf_index=-1)


@pytest.fixture
def minimal_drtc(tmp_path: Path) -> tuple[DRTCModel, HyDAMO]:
    """Minimal DRTCModel built from a bare HyDAMO instance — no GeoPackage load.

    Tests fill in only the HyDAMO tables they need, with only the columns that are used.
    """
    hydamo = HyDAMO()
    fm = FMModel()
    fm.time.refdate = 20160601
    fm.time.tstop = 3600
    drtc = DRTCModel(hydamo, fm, output_path=tmp_path)
    return drtc, hydamo


def test_resolve_management_structure_pump(
    minimal_drtc: tuple[DRTCModel, HyDAMO],
) -> None:
    drtc, hydamo = minimal_drtc
    hydamo.pumps = ExtendedDataFrame(
        data={"globalid": ["test-pump-guid"], "code": ["P_TEST"]}
    )

    row = pd.Series({"pompid": "test-pump-guid", "regelmiddelid": "some-id"})
    assert drtc._resolve_management_structure(row) == ("pump", "P_TEST")


def test_resolve_management_structure_pump_not_in_hydamo_returns_none(
    minimal_drtc: tuple[DRTCModel, HyDAMO],
) -> None:
    drtc, hydamo = minimal_drtc
    hydamo.pumps = ExtendedDataFrame(data={"globalid": [], "code": []})

    row = pd.Series({"pompid": "missing-pump", "regelmiddelid": "some-id"})
    assert drtc._resolve_management_structure(row) is None


def test_resolve_management_structure_null_regelmiddelid_raises(
    minimal_drtc: tuple[DRTCModel, HyDAMO],
) -> None:
    drtc, _ = minimal_drtc

    row = pd.Series({"pompid": pd.NA, "regelmiddelid": pd.NA})
    with pytest.raises(ValueError, match="Only management_devices"):
        drtc._resolve_management_structure(row)


def test_resolve_management_structure_device_not_found_returns_none(
    minimal_drtc: tuple[DRTCModel, HyDAMO], caplog: pytest.LogCaptureFixture
) -> None:
    drtc, hydamo = minimal_drtc
    hydamo.management_device = ExtendedDataFrame(
        data={"globalid": ["other-guid"], "duikersifonhevelid": [None]}
    )

    row = pd.Series({"pompid": pd.NA, "regelmiddelid": "does-not-exist-guid"})
    with caplog.at_level(logging.WARNING, logger="hydrolib.dhydamo.core.drtc"):
        result = drtc._resolve_management_structure(row)

    assert result is None
    assert "does-not-exist-guid" in caplog.text


def test_resolve_management_structure_orifice_without_rweirs(
    minimal_drtc: tuple[DRTCModel, HyDAMO],
) -> None:
    # rweirs_df is empty, without an id column
    drtc, hydamo = minimal_drtc
    hydamo.management_device = ExtendedDataFrame(
        data={"globalid": ["dev-guid"], "duikersifonhevelid": [None]}
    )
    hydamo.structures.compound_weir_structure_ids["dev-guid"] = "O_1"
    hydamo.structures.orifices_df = pd.DataFrame({"id": ["O_1"]})

    row = pd.Series({"pompid": pd.NA, "regelmiddelid": "dev-guid"})
    assert drtc._resolve_management_structure(row) == ("weir", "O_1")


def test_resolve_management_structure_universal_weir(
    minimal_drtc: tuple[DRTCModel, HyDAMO],
) -> None:
    # a weir with a profile is built as a universal weir, whose crest level RTC can steer
    drtc, hydamo = minimal_drtc
    hydamo.management_device = ExtendedDataFrame(
        data={"globalid": ["dev-guid"], "duikersifonhevelid": [None]}
    )
    hydamo.structures.compound_weir_structure_ids["dev-guid"] = "UW_1"
    hydamo.structures.uweirs_df = pd.DataFrame({"id": ["UW_1"]})

    row = pd.Series({"pompid": pd.NA, "regelmiddelid": "dev-guid"})
    assert drtc._resolve_management_structure(row) == ("weir", "UW_1")


def test_resolve_management_structure_culvert(
    minimal_drtc: tuple[DRTCModel, HyDAMO],
) -> None:
    drtc, hydamo = minimal_drtc
    hydamo.management_device = ExtendedDataFrame(
        data={
            "globalid": ["dev-guid"],
            "duikersifonhevelid": ["culv-guid"],
        }
    )
    hydamo.culverts = ExtendedGeoDataFrame(
        geotype=LineString,
        required_columns=["globalid", "code", "geometry"],
        data={
            "globalid": ["culv-guid"],
            "code": ["C_TEST"],
            "geometry": [LineString([(0, 0), (1, 0)])],
        },
    )

    row = pd.Series({"pompid": pd.NA, "regelmiddelid": "dev-guid"})
    assert drtc._resolve_management_structure(row) == ("culvert", "C_TEST")


@pytest.mark.parametrize(
    ("attribute", "crestlevel", "expected"),
    [
        ("rweirs_df", 15.2, 15.2),  # the structure's own crest level
        ("uweirs_df", 15.2, 15.2),  # also for universal weirs
        ("uweirs_df", 18.0, 16.0),  # limited to the upper bound of the controller
        ("uweirs_df", 12.0, 14.0),  # limited to the lower bound of the controller
    ],
)
def test_initial_pid_setting_crest_level(
    minimal_drtc: tuple[DRTCModel, HyDAMO],
    attribute: str,
    crestlevel: float,
    expected: float,
) -> None:
    drtc, hydamo = minimal_drtc
    setattr(
        hydamo.structures,
        attribute,
        pd.DataFrame({"id": ["S_TEST"], "crestlevel": [crestlevel]}),
    )
    drtc.add_pid_controller(
        structure_id="S_TEST",
        steering_variable="Crest level (s)",
        target_variable="Water level (op)",
        setpoint=15.0,
        observation_location="Obs_TEST",
        lower_bound=14.0,
        upper_bound=16.0,
    )
    assert (
        drtc._initial_pid_setting("S_TEST", drtc.pid_controllers["S_TEST"]) == expected
    )


def test_initial_pid_setting_without_structure_setting(
    minimal_drtc: tuple[DRTCModel, HyDAMO],
) -> None:
    # no setting available for the structure: start at the upper bound, as before
    drtc, _ = minimal_drtc
    drtc.add_pid_controller(
        structure_id="S_UNKNOWN",
        steering_variable="Crest level (s)",
        target_variable="Water level (op)",
        setpoint=15.0,
        observation_location="Obs_TEST",
        lower_bound=14.0,
        upper_bound=16.0,
    )
    assert (
        drtc._initial_pid_setting("S_UNKNOWN", drtc.pid_controllers["S_UNKNOWN"])
        == 16.0
    )


@pytest.mark.parametrize(
    ("lower_bound", "upper_bound"),
    [
        pytest.param(None, 16.0, id="no_lower_bound"),
        pytest.param(14.0, None, id="no_upper_bound"),
        pytest.param("not_a_number", 16.0, id="non_numeric_bound"),
    ],
)
def test_initial_pid_setting_without_usable_bounds(
    minimal_drtc: tuple[DRTCModel, HyDAMO],
    lower_bound: float | str | None,
    upper_bound: float | None,
) -> None:
    # without two numeric bounds the structure's own setting is used, not limited
    drtc, hydamo = minimal_drtc
    hydamo.structures.rweirs_df = pd.DataFrame({"id": ["S_TEST"], "crestlevel": [18.0]})
    drtc.add_pid_controller(
        structure_id="S_TEST",
        steering_variable="Crest level (s)",
        target_variable="Water level (op)",
        setpoint=15.0,
        observation_location="Obs_TEST",
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )
    assert drtc._initial_pid_setting("S_TEST", drtc.pid_controllers["S_TEST"]) == 18.0


def test_pid_controller_with_setpoint_series(
    minimal_drtc: tuple[DRTCModel, HyDAMO], tmp_path: Path
) -> None:
    drtc, _ = minimal_drtc
    setpoint = pd.Series(
        [13.0, 13.5, 14.0],
        index=pd.date_range("2016-06-01 00:00", periods=3, freq="h"),
    )
    drtc.add_pid_controller(
        structure_id="S_TEST",
        steering_variable="Crest level (s)",
        target_variable="Water level (op)",
        setpoint=setpoint,
        observation_location="Obs_TEST",
        lower_bound=12.0,
        upper_bound=15.0,
    )
    drtc.write_xml_v1()

    namespace = {"pi": "http://www.wldelft.nl/fews/PI"}
    series = (
        ET.parse(tmp_path / "rtc" / "timeseries_import.xml")
        .getroot()
        .findall("pi:series", namespace)
    )
    assert len(series) == 1
    header = series[0].find("pi:header", namespace)
    assert header is not None
    assert (
        header.findtext("pi:locationId", namespaces=namespace)
        == "[PID]Control group S_TEST/PID Rule"
    )
    assert header.findtext("pi:parameterId", namespaces=namespace) == "SP"
    # the attributes of each header element, by tag without the namespace
    attributes = {element.tag.split("}")[1]: element.attrib for element in header}
    assert attributes["timeStep"] == {
        "unit": "minute",
        "multiplier": "60",
        "divider": "1",
    }
    assert attributes["startDate"] == {"date": "2016-06-01", "time": "00:00:00"}
    assert attributes["endDate"] == {"date": "2016-06-01", "time": "02:00:00"}
    events = [event.attrib for event in series[0].findall("pi:event", namespace)]
    assert events == [
        {"date": "2016-06-01", "time": "00:00:00", "value": "13.0"},
        {"date": "2016-06-01", "time": "01:00:00", "value": "13.5"},
        {"date": "2016-06-01", "time": "02:00:00", "value": "14.0"},
    ]
    # the tools config refers to the series instead of a fixed setpoint
    tools = (tmp_path / "rtc" / "rtcToolsConfig.xml").read_text()
    assert "<setpointSeries>[SP]Control group S_TEST/PID Rule</setpointSeries>" in tools


def test_write_warns_for_missing_observation_point(
    minimal_drtc: tuple[DRTCModel, HyDAMO], caplog: pytest.LogCaptureFixture
) -> None:
    drtc, hydamo = minimal_drtc
    hydamo.observationpoints.observation_points = gpd.GeoDataFrame(
        {"name": ["Obs_PRESENT"]}
    )
    drtc.add_pid_controller(
        structure_id="S_TEST",
        steering_variable="Crest level (s)",
        target_variable="Water level (op)",
        setpoint=13.0,
        observation_location="Obs_MISSING",
        lower_bound=12.0,
        upper_bound=15.0,
    )
    drtc.add_interval_controller(
        structure_id="O_TEST",
        steering_variable="Gate lower edge level (s)",
        target_variable="Discharge (op)",
        setpoint=1.0,
        observation_location="Obs_PRESENT",
        setting_below=12.8,
        setting_above=13.4,
    )

    with caplog.at_level(logging.WARNING, logger="hydrolib.dhydamo.core.drtc"):
        drtc.write_xml_v1()

    missing = [message for message in caplog.messages if "Obs_MISSING" in message]
    assert len(missing) == 1
    assert "S_TEST" in missing[0]
    assert not any("Obs_PRESENT" in message for message in caplog.messages)


def test_interval_controller_with_string_setpoint(
    minimal_drtc: tuple[DRTCModel, HyDAMO],
) -> None:
    drtc, _ = minimal_drtc
    drtc.add_interval_controller(
        structure_id="O_TEST",
        steering_variable="Gate lower edge level (s)",
        target_variable="Discharge (op)",
        setpoint="not_a_number",
        observation_location="Obs_TEST",
        setting_below=12.8,
        setting_above=13.4,
    )
    with pytest.raises(TypeError, match="must be a number or a pd.Series"):
        drtc.write_xml_v1()


def test_add_controller_keyword_only(minimal_drtc: tuple[DRTCModel, HyDAMO]) -> None:
    # the arguments are keyword-only, so required arguments can follow optional ones in the original order
    drtc, _ = minimal_drtc
    with pytest.raises(ValidationError, match="Unexpected positional argument"):
        # positional arguments on purpose: they must be rejected
        drtc.add_pid_controller(
            "S_TEST", "Crest level (s)", "Water level (op)", 13.0, "Obs_TEST"
        )  # type: ignore[call-arg]


def test_only_timeseries_without_data(tmp_path: Path) -> None:
    fm = FMModel()
    fm.time.refdate = 20160601
    fm.time.tstop = 3600
    with pytest.raises(ValueError, match="`rtc_timeseriesdata` is required"):
        DRTCModel(HyDAMO(), fm, output_path=tmp_path, rtc_onlytimeseries=True)


def _only_timeseries_fm() -> FMModel:
    fm = FMModel()
    fm.time.refdate = 20200101
    fm.time.tstop = 86400
    return fm


def _timeseries(structure_id: str) -> pd.DataFrame:
    return pd.DataFrame(
        {structure_id: [27.0, 27.2]},
        index=pd.date_range("2020-01-01", periods=2, freq="D"),
    )


def _set_empty_management(hydamo: HyDAMO) -> None:
    hydamo.management.set_data(
        pd.DataFrame(columns=["code", "globalid", "regelmiddelid", "pompid"]),
        index_col=None,
    )


@pytest.mark.parametrize(
    ("table", "steering_variable"),
    [
        ("rweirs_df", "Crest level (s)"),
        ("uweirs_df", "Crest level (s)"),
        ("orifices_df", "Gate lower edge level (s)"),
        ("pumps_df", "Capacity (p)"),
        ("culverts_df", "Valve opening (s)"),
    ],
)
def test_only_timeseries_with_one_structure_type(
    tmp_path: Path, table: str, steering_variable: str
) -> None:
    # the tables of the other structure types are empty, without an id column
    hydamo = HyDAMO()
    setattr(hydamo.structures, table, pd.DataFrame({"id": ["S_1"]}))
    _set_empty_management(hydamo)

    drtc = DRTCModel(
        hydamo,
        _only_timeseries_fm(),
        output_path=tmp_path,
        rtc_onlytimeseries=True,
        rtc_timeseriesdata=_timeseries("S_1"),
    )

    assert drtc.time_controllers["S_1"]["steering_variable"] == steering_variable


def test_only_timeseries_without_management(tmp_path: Path) -> None:
    hydamo = HyDAMO()
    hydamo.structures.rweirs_df = pd.DataFrame({"id": ["S_1"]})
    hydamo.structures.orifices_df = pd.DataFrame({"id": ["O_1"]})
    hydamo.structures.pumps_df = pd.DataFrame({"id": ["P_1"]})

    drtc = DRTCModel(
        hydamo,
        _only_timeseries_fm(),
        output_path=tmp_path,
        rtc_onlytimeseries=True,
        rtc_timeseriesdata=_timeseries("S_1"),
    )

    assert list(drtc.time_controllers) == ["S_1"]


def test_only_timeseries_unknown_structure(tmp_path: Path) -> None:
    hydamo = HyDAMO()
    hydamo.structures.rweirs_df = pd.DataFrame({"id": ["S_1"]})
    _set_empty_management(hydamo)
    fm = _only_timeseries_fm()
    timeseries = _timeseries("XYZ")

    with pytest.raises(ValueError, match="'XYZ'"):
        DRTCModel(
            hydamo,
            fm,
            output_path=tmp_path,
            rtc_onlytimeseries=True,
            rtc_timeseriesdata=timeseries,
        )


def test_state_from_file_missing(
    minimal_drtc: tuple[DRTCModel, HyDAMO], tmp_path: Path
) -> None:
    drtc, _ = minimal_drtc
    missing = tmp_path / "no_state"
    missing.mkdir()
    with pytest.raises(FileNotFoundError, match="state_export.xml not found"):
        drtc.set_state_from_file(missing)


def test_state_from_file_without_items(
    minimal_drtc: tuple[DRTCModel, HyDAMO], tmp_path: Path
) -> None:
    drtc, _ = minimal_drtc
    empty = tmp_path / "state_export.xml"
    empty.write_text(
        '<?xml version="1.0"?><treeVector xmlns="http://www.wldelft.nl/fews"/>'
    )
    with pytest.raises(ValueError, match="No state items"):
        drtc.set_state_from_file(empty)


@pytest.mark.parametrize(
    ("with_statepi", "check_time", "message"),
    [
        pytest.param(
            False, True, "the time of the state is not checked", id="no_statepi"
        ),
        pytest.param(True, False, None, id="time_not_checked"),
    ],
)
def test_state_from_file_time_check(
    minimal_drtc: tuple[DRTCModel, HyDAMO],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    with_statepi: bool,
    check_time: bool,
    message: str | None,
) -> None:
    drtc, _ = minimal_drtc
    folder = tmp_path / "state"
    folder.mkdir()
    (folder / "state_export.xml").write_bytes(
        (RTC_STATE / "state_export.xml").read_bytes()
    )
    if with_statepi:
        (folder / "statePI.xml").write_bytes((RTC_STATE / "statePI.xml").read_bytes())
    with caplog.at_level(logging.INFO, logger="hydrolib.dhydamo.core.drtc"):
        drtc.set_state_from_file(folder, check_time=check_time)

    assert drtc.state_from_file
    assert not any("The RTC state is valid for" in msg for msg in caplog.messages)
    if message is not None:
        assert any(message in msg for msg in caplog.messages)
