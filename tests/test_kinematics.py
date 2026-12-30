"""kinematics.py 单元测试：基准点、配置分支、多圈边界、奇异、坐标系与异常。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fanuc_ls_converter.kinematics import (
    DEFAULT_RAIL_LIMITS_MM,
    DEFAULT_SCANNER_OFFSET_MM,
    ConfigParseError,
    FanucConfig,
    KinematicsError,
    LimitRepairResult,
    LinearSegmentSingularity,
    UnreachablePoseError,
    analyze_linear_segment_singularity,
    check_joint_limits,
    convert_cartesian_pose,
    estimate_scanner_shift_mm,
    forward_kinematics,
    get_model,
    inverse_kinematics,
    j3_interlock_range,
    pulse_transform_matrix,
    remap_joints_preserve_pulses,
    repair_pose_limits,
    rotation_angle_deg,
    rot_to_wpr,
    unwind_wrist_axis_sequence,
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


# ------- 限位检查与超限自动修复 -------


def test_j3_interlock_range_125l_only():
    model = get_model("125L")
    assert j3_interlock_range(30.0, get_model("210F")) is None
    assert j3_interlock_range(0.0, model) == pytest.approx((-79.0, 180.0))
    lo_mid, hi_mid = j3_interlock_range(30.0, model)
    assert lo_mid == pytest.approx(-103.412, abs=1e-2)
    assert hi_mid == pytest.approx(150.0)
    assert j3_interlock_range(76.0, model) == pytest.approx((-120.72, 104.0))
    assert j3_interlock_range(80.0, model) == pytest.approx((-120.72, 100.0))


def test_check_joint_limits_soft_and_interlock():
    model = get_model("125L")
    assert check_joint_limits((0.0, 30.0, -40.0, 0.0, -30.0, 0.0), model) == ()

    bad = (0.0, 30.0, -180.0, 0.0, 130.0, 0.0)
    warnings = check_joint_limits(bad, model)
    assert len(warnings) == 3
    assert any("J3=-180.000" in w for w in warnings)
    assert any("J5=130.000" in w for w in warnings)
    assert any("互锁超限" in w for w in warnings)
    assert len(check_joint_limits(bad, model, include_interlock=False)) == 2

    margin = check_joint_limits((0.0, 75.9, -40.0, 0.0, -30.0, 0.0), model, margin_deg=1.0)
    assert any("J2=75.900" in w for w in margin)


def test_unwind_wrist_axis_sequence_folds_and_keeps_linear_turn():
    assert unwind_wrist_axis_sequence([], []) == ()
    assert unwind_wrist_axis_sequence([10.0, -20.0, 30.0], [False, False, False]) == (0, 0, 0)
    # 单点超限折回最近整圈
    assert unwind_wrist_axis_sequence([-378.768, -18.768], [False, False]) == (1, 0)
    # L/C 连续段整体解绕，段内不切圈
    assert unwind_wrist_axis_sequence([10.0, 355.0, 715.0], [True, True, True]) == (-1, -1, -1)
    # 非连续段允许逐点切圈
    assert unwind_wrist_axis_sequence([10.0, 355.0, 715.0], [False, False, False]) == (0, -1, -2)


def test_repair_pose_limits_l1_rail_far_reach():
    model = get_model("125L")
    joints = (-20.0, 76.5, -60.0, 10.0, -50.0, 20.0)
    assert check_joint_limits(joints, model)
    result = repair_pose_limits(joints, model, rail_mm=725.515)
    assert isinstance(result, LimitRepairResult)
    assert result.level == "L1_RAIL"
    assert result.pos_shift_mm == 0.0
    assert result.rot_shift_deg == 0.0
    assert result.rail_delta_mm == pytest.approx(30.777, abs=0.05)
    assert result.rail_mm == pytest.approx(725.515 + result.rail_delta_mm)
    assert check_joint_limits(result.joints_deg, model) == ()
    # 导轨补偿后世界位姿零误差：基坐标 X 等量平移，Y/Z 与姿态不变
    fk0 = forward_kinematics(joints, model)
    fk1 = forward_kinematics(result.joints_deg, model)
    assert fk1.xyz_mm[0] == pytest.approx(fk0.xyz_mm[0] - result.rail_delta_mm, abs=1e-6)
    assert fk1.xyz_mm[1] == pytest.approx(fk0.xyz_mm[1], abs=1e-6)
    assert fk1.xyz_mm[2] == pytest.approx(fk0.xyz_mm[2], abs=1e-6)
    assert rotation_angle_deg(fk0.rotation, fk1.rotation) < 1e-6
    assert "导轨 725.515 -> " in result.detail
    assert "无损" in result.detail


def test_repair_pose_limits_l2_pose_without_rail_keeps_attitude():
    model = get_model("125L")
    joints = (80.0, 77.0, -40.0, 10.0, -50.0, 20.0)
    result = repair_pose_limits(joints, model)
    assert result.level == "L2_POSE"
    assert result.rail_mm is None
    assert result.rail_delta_mm == 0.0
    assert result.pos_shift_mm == pytest.approx(16.318, abs=0.1)
    assert result.pos_shift_mm < 20.0
    assert result.rot_shift_deg == 0.0
    assert result.joints_deg[1] == pytest.approx(75.8, abs=0.05)
    assert check_joint_limits(result.joints_deg, model) == ()
    assert "法兰偏移" in result.detail
    assert "姿态误差 0.000°" in result.detail


def test_repair_pose_limits_l2_clamp_extreme_j5():
    model = get_model("125L")
    joints = (10.0, 20.0, -40.0, 10.0, 150.0, 20.0)
    result = repair_pose_limits(joints, model, rail_mm=725.515)
    assert result.level == "L2_CLAMP"
    assert result.rail_delta_mm == 0.0
    assert result.joints_deg[4] == pytest.approx(124.8, abs=1e-6)
    assert result.pos_shift_mm > 0.0
    assert result.rot_shift_deg > 0.0
    assert check_joint_limits(result.joints_deg, model) == ()


def test_default_rail_limits_avoid_end_stop_overrun():
    model = get_model("125L")
    assert DEFAULT_RAIL_LIMITS_MM == (-50.0, 3450.0)

    # 状态：负端边界不得把导轨推过 -50 mm 顶到机械硬限位
    neg_joints = (80.143, 57.072, -49.499, 120.277, -126.260, -132.530)
    neg_result = repair_pose_limits(neg_joints, model, rail_mm=0.02)
    assert neg_result.rail_mm == pytest.approx(0.02)
    assert neg_result.rail_delta_mm == 0.0
    assert neg_result.level == "L2_CLAMP"
    assert check_joint_limits(neg_result.joints_deg, model) == ()

    # 状态：显式放宽至控制柜软限位时仍可走 L1 导轨补偿
    wide_result = repair_pose_limits(
        neg_joints, model, rail_mm=0.02, rail_limits_mm=(-100.0, 3500.0)
    )
    assert wide_result.level == "L1_RAIL"
    assert wide_result.rail_mm < -50.0

    # 状态：正端边界不得把导轨推过 3450 mm 顶到机械硬限位
    pos_joints = (87.033, 78.530, -29.554, -74.480, -90.969, -52.482)
    pos_result = repair_pose_limits(pos_joints, model, rail_mm=3422.572)
    assert pos_result.rail_mm == pytest.approx(3422.572)
    assert pos_result.rail_delta_mm == 0.0
    assert pos_result.level == "L2_POSE"
    assert check_joint_limits(pos_result.joints_deg, model) == ()


def test_estimate_scanner_shift_l1_rail_zero_and_l2_clamp_lever():
    model = get_model("125L")
    assert DEFAULT_SCANNER_OFFSET_MM == (-433.43, 0.08, 561.80)

    rail_joints = (-20.0, 76.5, -60.0, 10.0, -50.0, 20.0)
    rail_result = repair_pose_limits(rail_joints, model, rail_mm=725.515)
    assert rail_result.level == "L1_RAIL"
    rail_shift = estimate_scanner_shift_mm(
        rail_joints,
        rail_result.joints_deg,
        model,
        rail_delta_mm=rail_result.rail_delta_mm,
    )
    for value in rail_shift:
        assert abs(value) < 1e-6

    clamp_joints = (10.0, 20.0, -40.0, 10.0, 150.0, 20.0)
    clamp_result = repair_pose_limits(clamp_joints, model, rail_mm=725.515)
    assert clamp_result.level == "L2_CLAMP"
    wrist_shift, scanner_shift, radial_out, dz_mm = estimate_scanner_shift_mm(
        clamp_joints, clamp_result.joints_deg, model
    )
    assert wrist_shift < 1e-6
    # 710 mm 杠杆把腕部纯转动放大成大幅扫描球侧摆
    assert scanner_shift > 100.0
    assert scanner_shift > wrist_shift * 100.0 + 100.0
    assert abs(radial_out) > 1.0 and abs(dz_mm) > 1.0
    assert scanner_shift > clamp_result.pos_shift_mm * 2.0


def test_analyze_linear_segment_singularity_near_j5_zero():
    model = get_model("125L")
    joints_a = (-20.0, 30.0, -40.0, 0.0, -2.0, 0.0)
    joints_b = (-20.0, 30.0, -40.0, 60.0, -3.0, -30.0)
    result = analyze_linear_segment_singularity(joints_a, joints_b, model)
    assert isinstance(result, LinearSegmentSingularity)
    assert result.min_abs_j5_deg < 4.0
    assert 0.0 <= result.min_t <= 1.0
    assert result.wjnt_scanner_dev_mm > 0.0
    assert result.wjnt_max_rot_dev_deg > 0.0
    assert result.wjnt_flange_dev_mm < 0.05

    safe = analyze_linear_segment_singularity(
        (0.0, 30.0, -40.0, 0.0, -30.0, 0.0),
        (0.0, 30.0, -40.0, 10.0, -30.0, 10.0),
        model,
    )
    assert safe.min_abs_j5_deg >= 5.0
    assert safe.wjnt_flange_dev_mm == 0.0
    assert safe.wjnt_scanner_dev_mm == 0.0
    assert safe.wjnt_max_rot_dev_deg == 0.0


def test_repair_pose_limits_negative_j4_keeps_turn():
    model = get_model("125L")
    rail_joints = (20.0, 77.0, -40.0, -185.0, -50.0, 20.0)
    rail_result = repair_pose_limits(rail_joints, model, rail_mm=725.515)
    assert rail_result.level == "L1_RAIL"
    assert rail_result.joints_deg[3] == pytest.approx(-185.154, abs=0.5)
    assert rail_result.joints_deg[3] < 0.0
    assert check_joint_limits(rail_result.joints_deg, model) == ()

    pose_joints = (10.0, 78.0, -30.0, -185.0, -30.0, 0.0)
    pose_result = repair_pose_limits(pose_joints, model, rail_mm=725.515)
    assert pose_result.level == "L2_POSE"
    assert pose_result.joints_deg[3] == pytest.approx(-184.84, abs=0.5)
    assert pose_result.joints_deg[3] < 0.0


def test_analyze_rs_world_singularity_priority():
    model = get_model("125L")
    joints_a = (51.121, 32.441, 3.159, 117.976, -11.253, -130.465)
    joints_b = (55.508, 26.991, 12.86, -25.501, -5.139, -86.446)
    result = analyze_linear_segment_singularity(joints_a, joints_b, model)
    assert result.rs_world_min_j5_deg is not None
    assert result.slerp_min_j5_deg is not None
    assert result.rs_world_min_j5_deg < 4.0
    assert result.slerp_min_j5_deg >= 4.4
    assert result.min_abs_j5_deg == pytest.approx(result.rs_world_min_j5_deg)
    assert result.needs_wjnt_reason == "SINGULARITY"
    assert result.wjnt_scanner_dev_mm > 0.0
    assert result.wjnt_flange_dev_mm < 0.05


def test_analyze_rs_world_mid_limit_without_wjnt_limit():
    model = get_model("125L")
    joints_a = (-52.14, -26.14, -2.26, 16.58, -72.22, 118.54)
    joints_b = (-26.01, -27.58, 35.46, 171.14, -116.54, 82.27)
    assert check_joint_limits(joints_a, model) == ()
    assert check_joint_limits(joints_b, model) == ()
    result = analyze_linear_segment_singularity(joints_a, joints_b, model)
    assert "J5" in result.mid_limit_axes
    assert result.wjnt_mid_limit_axes == ()
    assert result.needs_wjnt_reason == "MID_LIMIT"
    assert result.wjnt_scanner_dev_mm > 0.0


def test_analyze_turn_reversal_reason():
    model = get_model("125L")
    joints_a = (-20.0, 30.0, -40.0, 0.0, -30.0, 0.0)
    joints_b = (-20.0, 30.0, -40.0, 60.0, -30.0, 200.0)
    result = analyze_linear_segment_singularity(joints_a, joints_b, model)
    assert result.needs_wjnt_reason == "TURN_REVERSAL"
    assert abs(result.turn_mismatch_deg[1]) == pytest.approx(360.0, abs=1.0)
    assert max(abs(v) for v in result.turn_mismatch_deg) > 30.0


def test_unwind_cut_prefers_large_j_span_over_scan():
    shifts = unwind_wrist_axis_sequence(
        [380.0, 30.0, 32.0, 35.0],
        [False, False, True, True],
        lo_deg=-360.0,
        hi_deg=360.0,
    )
    assert shifts == (-1, 0, 0, 0)
    forced = unwind_wrist_axis_sequence(
        [370.0, 10.0, -10.0],
        [False, True, False],
        lo_deg=-360.0,
        hi_deg=360.0,
    )
    assert forced == (-1, -1, 0)
