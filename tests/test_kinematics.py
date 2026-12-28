"""kinematics.py 单元测试：基准点、配置分支、多圈边界、奇异、坐标系与异常。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fanuc_ls_converter.kinematics import (
    ConfigParseError,
    FanucConfig,
    KinematicsError,
    UnreachablePoseError,
    convert_cartesian_pose,
    forward_kinematics,
    get_model,
    inverse_kinematics,
    pulse_transform_matrix,
    remap_joints_preserve_pulses,
    rotation_angle_deg,
    rot_to_wpr,
    wpr_to_rot,
)
from fanuc_ls_converter.validation_data import verify_benchmark

# 8 组 CONFIG 分支组合对应的关节角样本
CONFIG_SAMPLES = [
    ("FDB", (0.0, -50.0, -120.0, 0.0, 30.0, 0.0)),
    ("FDT", (0.0, -20.0, -80.0, 0.0, 30.0, 0.0)),
    ("FUB", (0.0, -50.0, 60.0, 0.0, 30.0, 0.0)),
    ("FUT", (0.0, -50.0, -20.0, 0.0, 30.0, 0.0)),
    ("NDB", (0.0, -50.0, -120.0, 0.0, -30.0, 0.0)),
    ("NDT", (0.0, -20.0, -80.0, 0.0, -30.0, 0.0)),
    ("NUB", (0.0, -50.0, 60.0, 0.0, -30.0, 0.0)),
    ("NUT", (0.0, -50.0, -20.0, 0.0, -30.0, 0.0)),
]


def test_benchmark_210f_and_125l():
    summary = verify_benchmark()
    assert len(summary.points_210f) == 12
    assert len(summary.points_125l) == 4
    assert summary.max_210f_fk_mm < 0.2
    for item in summary.points_210f:
        if item.name != "210F_S06":
            assert item.fk_pos_err_mm < 0.04
    assert summary.max_210f_ik_mm < 1e-6
    assert summary.max_210f_ik_deg < 1e-4
    assert summary.mean_210f_joint_deg < 0.005
    assert summary.max_125l_fk_mm < 0.35


@pytest.mark.parametrize(("letters", "joints"), CONFIG_SAMPLES)
def test_all_config_branches_roundtrip(letters, joints):
    model = get_model("210F")
    fk = forward_kinematics(joints, model)
    assert fk.config.letters() == letters

    ik = inverse_kinematics(fk.xyz_mm, fk.wpr_deg, fk.config, model)
    assert ik.config == fk.config
    assert ik.pos_err_mm < 1e-6
    assert ik.rot_err_deg < 1e-6

    fk2 = forward_kinematics(ik.joints_deg, model)
    assert math.dist(fk.xyz_mm, fk2.xyz_mm) < 1e-6
    assert rotation_angle_deg(fk.rotation, fk2.rotation) < 1e-6


@pytest.mark.parametrize("j1", [-180.0, 179.999, -180.001, -248.71, 229.46])
@pytest.mark.parametrize("t4", [-1, 0, 1])
@pytest.mark.parametrize("t6", [-1, 0, 1])
def test_multiturn_and_boundary_roundtrip(j1, t4, t6):
    model = get_model("210F")
    joints = (j1, 20.0, 30.0, 10.0 + 360.0 * t4, -35.0, -20.0 + 360.0 * t6)
    fk = forward_kinematics(joints, model)
    assert fk.config.t1 == int(math.floor((j1 + 180.0 + 1e-9) / 360.0))
    assert fk.config.t4 == t4
    assert fk.config.t6 == t6

    ik = inverse_kinematics(fk.xyz_mm, fk.wpr_deg, fk.config, model)
    assert ik.pos_err_mm < 1e-6
    assert ik.rot_err_deg < 1e-6
    for got, expected in zip(ik.joints_deg, joints):
        assert abs(got - expected) < 1e-6


@pytest.mark.parametrize("j5", [0.0, 180.0, -180.0])
@pytest.mark.parametrize("with_prev", [False, True])
def test_wrist_singular(j5, with_prev):
    model = get_model("210F")
    joints = (20.0, 25.0, 30.0, 15.0 if j5 == 0.0 else 0.0, j5, -25.0)
    fk = forward_kinematics(joints, model)
    prev = (20.0, 25.0, 30.0, 33.0, 0.0, -40.0) if with_prev else None

    ik = inverse_kinematics(
        fk.xyz_mm, fk.wpr_deg, fk.config, model, prev_joints_deg=prev
    )
    assert ik.singular
    assert ik.pos_err_mm < 1e-4
    assert ik.rot_err_deg < 1e-4
    if with_prev:
        assert abs(ik.joints_deg[3] - 33.0) < 1e-6
    else:
        assert abs(ik.joints_deg[3]) < 1e-6


@pytest.mark.parametrize(
    ("w", "p", "r"),
    [(30.0, 90.0, 40.0), (-120.0, 90.0, 75.0), (45.0, -90.0, -60.0)],
)
def test_rot_to_wpr_gimbal_lock(w, p, r):
    rot = wpr_to_rot(w, p, r)

    out_ref = rot_to_wpr(rot, reference_wpr=(w, p, r))
    assert out_ref[1] == p
    assert rotation_angle_deg(wpr_to_rot(*out_ref), rot) < 1e-9

    out_none = rot_to_wpr(rot)
    assert out_none[1] == p
    assert rotation_angle_deg(wpr_to_rot(*out_none), rot) < 1e-9


def test_rot_to_wpr_boundary_continuity():
    rot_w = wpr_to_rot(-179.9999, 20.0, 0.0)
    out_w = rot_to_wpr(rot_w, reference_wpr=(179.9999, 20.0, 0.0))
    assert out_w[0] == pytest.approx(179.9999, abs=1e-6)
    assert rotation_angle_deg(wpr_to_rot(*out_w), rot_w) < 1e-3

    rot_r = wpr_to_rot(-179.999, 20.0, -179.9999)
    out_r = rot_to_wpr(rot_r, reference_wpr=(-179.999, 20.0, 179.9999))
    assert out_r[2] == pytest.approx(179.9999, abs=1e-6)
    assert rotation_angle_deg(wpr_to_rot(*out_r), rot_r) < 1e-3


def test_uframe_utool_roundtrip():
    source = get_model("210F")
    target = get_model("125L")
    uf = (100.0, -200.0, 50.0, 10.0, -5.0, 20.0)
    ut = (50.0, 0.0, 120.0, 0.0, 0.0, 15.0)
    joints = (-30.0, 25.0, -40.0, 60.0, -25.0, 30.0)

    fk = forward_kinematics(
        joints, source, uframe_xyzwpr=uf, utool_xyzwpr=ut
    )
    ik = inverse_kinematics(
        fk.xyz_mm,
        fk.wpr_deg,
        fk.config,
        source,
        uframe_xyzwpr=uf,
        utool_xyzwpr=ut,
    )
    assert ik.pos_err_mm < 1e-6
    assert ik.rot_err_deg < 1e-6
    for got, expected in zip(ik.joints_deg, joints):
        assert abs(got - expected) < 1e-6

    conv = convert_cartesian_pose(
        fk.xyz_mm,
        fk.wpr_deg,
        fk.config,
        source,
        target,
        uframe_xyzwpr=uf,
        utool_xyzwpr=ut,
    )
    assert conv.ik_pos_err_mm < 1e-6
    assert conv.ik_rot_err_deg < 1e-6
    assert conv.roundtrip_joint_err_deg < 1e-6
    assert conv.target_config.format() == "N U T, 0, 0, 0"

    expected = forward_kinematics(
        joints, target, uframe_xyzwpr=uf, utool_xyzwpr=ut
    )
    assert math.dist(conv.target_xyz_mm, expected.xyz_mm) < 1e-6
    assert (
        rotation_angle_deg(
            wpr_to_rot(*conv.target_wpr_deg), expected.rotation
        )
        < 1e-6
    )


def test_unreachable_pose_raises():
    model = get_model("210F")
    with pytest.raises(UnreachablePoseError):
        inverse_kinematics(
            (50000.0, 0.0, 0.0), (0.0, 0.0, 0.0), "N U T, 0, 0, 0", model
        )


@pytest.mark.parametrize(
    "bad",
    ["X U T, 0, 0, 0", "NUT", "N U T, 0, 0", 123],
)
def test_config_parse_error(bad):
    with pytest.raises(ConfigParseError):
        FanucConfig.parse(bad)


def test_invalid_config_string_raises():
    model = get_model("210F")
    with pytest.raises(ConfigParseError):
        inverse_kinematics(
            (1800.0, 0.0, 1200.0), (180.0, -60.0, 0.0), "bad", model
        )


def test_limit_warnings():
    model = get_model("210F")
    joints = (190.0, 20.0, 30.0, 10.0, -35.0, -20.0)
    fk = forward_kinematics(joints, model)
    ik = inverse_kinematics(fk.xyz_mm, fk.wpr_deg, fk.config, model)
    assert len(ik.limit_warnings) == 1
    assert "J1=190.000" in ik.limit_warnings[0]
    assert "210F" in ik.limit_warnings[0]


def test_get_model_overrides():
    base = get_model("210F")
    assert (base.d4_mm, base.d6_mm) == (1280.0, 235.0)
    target = get_model("125L")
    assert (target.d4_mm, target.d6_mm) == (1730.0, 215.0)

    custom = get_model("210f", d4_override=1730.0, d6_override=215.0)
    assert custom.name == "210F"
    assert (custom.d4_mm, custom.d6_mm) == (1730.0, 215.0)

    d4_only = get_model("210F", d4_override=1300.0)
    assert (d4_only.d4_mm, d4_only.d6_mm) == (1300.0, 235.0)

    with pytest.raises(KinematicsError):
        get_model("UNKNOWN")


def test_benchmark_125l_real_8_points():
    summary = verify_benchmark()
    assert len(summary.points_125l_real) == 8
    assert summary.max_125l_real_fk_mm < 0.03
    assert summary.max_125l_real_fk_deg < 0.002
    assert summary.max_125l_real_joint_deg < 0.002


def test_pulse_transform_matrix_and_remap():
    src = get_model("210F")
    dst = get_model("125L")
    t = pulse_transform_matrix(src, dst)
    ratios = [0.99604738, 1.16566269, 1.24015404, 1.26476786, 1.26149348, 1.2068299]
    for i, ratio in enumerate(ratios):
        assert t[i, i] == pytest.approx(ratio, abs=1e-6)
    assert t[2, 1] == pytest.approx(0.07449135, abs=1e-6)
    assert t[4, 3] == pytest.approx(-0.00337354, abs=1e-6)
    assert t[5, 3] == pytest.approx(-0.00249754, abs=1e-6)
    assert t[5, 4] == pytest.approx(-0.00249867, abs=1e-6)

    back = pulse_transform_matrix(dst, src)
    assert np.max(np.abs(back @ t - np.eye(6))) < 1e-9

    mapped = remap_joints_preserve_pulses(
        (-0.260, 63.887, -26.013, -3.254, -3.995, 3.377), src, dst
    )
    assert mapped[1] == pytest.approx(74.471, abs=0.01)
    assert mapped[2] == pytest.approx(-27.501, abs=0.01)

    with pytest.raises(KinematicsError):
        pulse_transform_matrix(get_model("165F"), dst)


def test_live_spc_encoder_validation():
    model = get_model("210F")
    diff = [-263, 317, -458, 9, -8622484, -52845]
    moved = remap_joints_preserve_pulses(
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), model, model, master_pulse_diff=diff
    )
    expected = (0.0, 0.0, 0.0, 0.0, -30.0, 0.0)
    for got, exp in zip(moved, expected):
        assert abs(got - exp) < 0.002

    zero = remap_joints_preserve_pulses(
        (-0.260, 63.887, -26.013, -3.254, -3.995, 3.377),
        model,
        model,
        master_pulse_diff=[0] * 6,
    )
    for got, exp in zip(zero, (-0.260, 63.887, -26.013, -3.254, -3.995, 3.377)):
        assert abs(got - exp) < 1e-9


def test_convert_cartesian_pose_preserve_pulses():
    src = get_model("210F")
    dst = get_model("125L")
    joints = (-69.0, 65.97, -17.6, 4.6, -54.0, 17.5)
    fk = forward_kinematics(joints, src)
    conv = convert_cartesian_pose(
        fk.xyz_mm,
        fk.wpr_deg,
        fk.config,
        src,
        dst,
        preserve_pulses=True,
    )
    assert conv.pulses_preserved is True
    assert conv.roundtrip_joint_err_deg < 1e-6
    assert conv.joints_deg[1] == pytest.approx(76.90, abs=0.01)
    assert any("125L" in w and "J2" in w for w in conv.limit_warnings)
