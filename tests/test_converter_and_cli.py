"""converter 与 cli 端到端测试：合成样本、报告、告警与现场真实 .LS 回归。"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from pathlib import Path

import pytest
from fanuc_ls2tp import parse_tp_sections

from fanuc_ls_converter import (
    ConvertOptions,
    check_joint_limits,
    compile_ls_text_to_tp,
    convert_ls_text,
    convert_path,
    forward_kinematics,
    get_model,
    main,
    parse_ls,
    read_ls_file,
    remap_joints_preserve_pulses,
)
from fanuc_ls_converter.kinematics import rotation_angle_deg, wpr_to_rot
from fanuc_ls_converter.ls_io import (
    GP1Block,
    LSProgram,
    format_gp1_cartesian,
    format_gp1_joint,
    is_tp_ls_text,
)

# ------- 合成样本 -------

JOINT_HOME = (0.0, 0.0, 0.0, 0.0, -30.0, 0.0)
JOINT_A = (-111.239, 26.073, -40.921, -69.138, -23.560, 28.632)

EXPECTED_CSV_HEADERS = [
    "源文件", "相对路径", "程序名", "编码", "点数", "已转换", "保留", "失败",
    "最大IK位置误差(mm)", "最大IK姿态误差(deg)", "最大回代关节误差(deg)",
    "告警数", "错误数", "错误摘要", "关节版输出", "笛卡尔版输出",
    "L1无损修复", "L2微调",
    "WJNT补丁数", "高风险点数", "中风险点数", "低风险点数", "高风险点号清单",
    "TP输出", "TP编译状态",
]


def _build_sample_ls(newline: str = "\r\n", *, uf_cart: int = 2) -> str:
    """构建含关节点、L 引用点、非零 UF 点与 GP3 组的合成 TP 程序。"""
    model = get_model("210F")
    fk_home = forward_kinematics(JOINT_HOME, model)
    fk_a = forward_kinematics(JOINT_A, model)

    head = [
        "/PROG  TESTSYN1",
        "/ATTR",
        "OWNER\t\t= MNEDITOR;",
        'COMMENT\t\t= "SYNTHETIC";',
        "FILE_NAME\t= OLDNAME;",
        "/MN",
        '   1:J P[1:"HOME"] 100% FINE    ;',
        "   2:L P[2:HOME] 1000mm/sec FINE    ;",
        "   3:J P[3] 100% FINE    ;",
        "   4:J P[4] 100% FINE    ;",
        "/POS",
    ]
    parts: list[str] = [newline.join(head) + newline]
    blocks = [
        (
            'P[1:"HOME"]',
            format_gp1_joint(0, 1, JOINT_HOME, newline=newline),
            "      .011",
        ),
        (
            'P[2:"HOME"]',
            format_gp1_cartesian(
                uf_cart, 1, fk_home.xyz_mm, fk_home.wpr_deg,
                fk_home.config.format(), newline=newline, ext_axis_mm=123.456,
            ),
            "   725.515",
        ),
        (
            "P[3]",
            format_gp1_cartesian(
                0, 1, fk_a.xyz_mm, fk_a.wpr_deg, fk_a.config.format(),
                newline=newline,
            ),
            "      .026",
        ),
        (
            "P[4]",
            format_gp1_joint(
                0, 1, JOINT_A, newline=newline,
                ext_axis_mm=45.0, ext_axis_label="J7",
            ),
            "      .000",
        ),
    ]
    for opener, body, ext_value in blocks:
        parts.append(opener + "{" + newline + "   GP1:" + newline)
        parts.append(body)
        parts.append(
            f"   GP3:{newline}\tUF : 0, UT : 1,\t{newline}"
            f"\tJ1={ext_value}  mm{newline}" + "};" + newline
        )
    parts.append("/END" + newline)
    return "".join(parts)


def _write_sample(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("ascii"))
    return path


def _gp1_of(program: LSProgram, index: int) -> GP1Block:
    for point in program.points:
        if point.index == index and point.gp1 is not None:
            return point.gp1
    raise AssertionError(f"未找到 P[{index}] 的 GP1")


def _gp1_body(text: str, program: LSProgram, index: int) -> str:
    gp1 = _gp1_of(program, index)
    return text[gp1.span[0]: gp1.span[1]]


def _gp3_blocks(text: str) -> list[str]:
    return re.findall(r"(?ms)^[ \t]*GP3:\r?\n.*?^\};", text)


# ------- 单文件转换模式 -------


@pytest.mark.parametrize(
    ("emit_joint", "emit_target", "expect_joint", "expect_target"),
    [
        (True, True, True, True),
        (True, False, True, False),
        (False, True, False, True),
    ],
)
def test_single_file_emit_modes(tmp_path, emit_joint, emit_target, expect_joint, expect_target):
    src = _write_sample(tmp_path / "src" / "TESTSYN1.LS", _build_sample_ls())
    out = tmp_path / "out"
    report = convert_path(
        src, out, ConvertOptions(), emit_joint=emit_joint, emit_target=emit_target
    )
    assert report.total_files == 1
    assert report.files[0].result.point_count == 4
    assert (out / "joint" / "TESTSYN1.LS").exists() is expect_joint
    assert (out / "125l" / "TESTSYN1.LS").exists() is expect_target
    assert (out / "conversion_report.json").exists()
    assert (out / "conversion_report.csv").exists()
    if expect_joint is False:
        assert not (out / "joint").exists()
    if expect_target is False:
        assert not (out / "125l").exists()


def test_single_file_explicit_outputs_do_not_leave_empty_dir(tmp_path):
    src_dir = tmp_path / "src"
    src = _write_sample(src_dir / "TESTSYN1.LS", _build_sample_ls())
    joint_out = tmp_path / "custom" / "joint_copy.LS"
    target_out = tmp_path / "custom" / "cart_copy.LS"
    report = convert_path(
        src, None, ConvertOptions(),
        joint_out=joint_out, target_out=target_out, write_report=False,
    )
    assert joint_out.exists()
    assert target_out.exists()
    assert not (src_dir / "converted").exists()
    assert report.report_json is None
    assert report.report_csv is None
    assert not (tmp_path / "custom" / "conversion_report.json").exists()


def test_convert_existing_joint_option(tmp_path):
    text = _build_sample_ls()
    src = _write_sample(tmp_path / "src" / "TESTSYN1.LS", text)
    original = parse_ls(text)
    joint_body_p1 = _gp1_body(text, original, 1)

    # 显式关闭保脉冲且不转原有关节点：125L 版仍为关节点，关节版原样保留
    default_report = convert_path(
        src, tmp_path / "out_default", ConvertOptions(preserve_pulses=False), write_report=False
    )
    default_result = default_report.files[0].result
    target_default = parse_ls(default_result.target_ls_text)
    assert _gp1_of(target_default, 1).kind == "joint"
    assert _gp1_body(default_result.target_ls_text, target_default, 1) == joint_body_p1
    assert default_result.converted_count == 2
    assert default_result.kept_count == 2

    # 关闭保脉冲但传入 --convert-existing-joint 后：125L 版关节点转成笛卡尔点
    options = ConvertOptions(convert_existing_joint_in_target=True, preserve_pulses=False)
    report = convert_path(src, tmp_path / "out_convert", options, write_report=False)
    result = report.files[0].result
    joint_out = parse_ls(result.joint_ls_text)
    target_out = parse_ls(result.target_ls_text)
    gp1_target = _gp1_of(target_out, 1)
    gp1_target_a = _gp1_of(target_out, 4)
    assert gp1_target.kind == "cartesian"
    assert gp1_target.xyz_mm is not None and gp1_target.wpr_deg is not None
    assert gp1_target_a.kind == "cartesian"
    # 关节版依旧保留原关节点字节
    assert _gp1_of(joint_out, 1).kind == "joint"
    assert _gp1_body(result.joint_ls_text, joint_out, 1) == joint_body_p1
    assert result.converted_count == 4
    assert result.kept_count == 0


# ------- 保脉冲换算 -------


def _build_single_cartesian_ls(joints_deg: tuple[float, ...]) -> str:
    """由 210F 关节角构建含单个笛卡尔点的最小 TP 程序。"""
    fk = forward_kinematics(joints_deg, get_model("210F"))
    nl = "\r\n"
    body = format_gp1_cartesian(0, 0, fk.xyz_mm, fk.wpr_deg, fk.config.format(), newline=nl)
    return (
        f"/PROG  PULSETEST{nl}/ATTR{nl}FILE_NAME\t= PULSETEST;{nl}/MN{nl}"
        f"   1:J P[1] 100% FINE    ;{nl}/POS{nl}"
        f"P[1]{{{nl}   GP1:{nl}{body}}};{nl}/END{nl}"
    )


def test_default_preserve_pulses_roundtrip_and_soft_limit_warning(tmp_path, capsys):
    source_joints = (0.0, 70.0, 0.0, 0.0, -30.0, 0.0)
    src = _write_sample(
        tmp_path / "src" / "PULSETEST.LS", _build_single_cartesian_ls(source_joints)
    )
    out = tmp_path / "out_preserve"
    code = main(["convert", str(src), "-o", str(out), "--no-auto-repair-limits"])
    captured = capsys.readouterr()
    assert code == 0
    assert "保脉冲换算: 开启" in captured.out
    assert "超限自动调整: 关闭" in captured.out
    assert "自动调整点数: L1 无损 0, L2 微调 0" in captured.out
    assert "超出软限位" in captured.out

    data = json.loads((out / "conversion_report.json").read_text(encoding="utf-8"))
    assert data["preserve_pulses"] is True
    assert data["auto_repair_limits"] is False
    assert data["repaired_l1_count"] == 0
    assert data["repaired_l2_count"] == 0
    assert data["files"][0]["preserve_pulses"] is True
    assert data["files"][0]["auto_repair_limits"] is False
    assert data["failed_count"] == 0
    point = data["files"][0]["points"][0]
    assert point["status"] == "converted"
    assert point["repair_level"] is None
    assert point["repair_detail"] is None
    assert point["rail_delta_mm"] == 0.0
    assert point["roundtrip_joint_err_deg"] < 1e-4
    assert point["source_joints_deg"] is not None
    assert point["joints_deg"] is not None
    expected = remap_joints_preserve_pulses(
        source_joints, get_model("210F"), get_model("125L")
    )
    assert max(abs(a - b) for a, b in zip(point["joints_deg"], expected)) < 1e-2
    assert check_joint_limits(point["joints_deg"], get_model("125L"))
    assert any("125L J2" in msg and "超出软限位" in msg for msg in point["warnings"])
    assert all("自动调整" not in msg for msg in point["warnings"])


def test_cli_no_preserve_pulses_reverts_same_joint_mode(tmp_path, capsys):
    source_joints = (0.0, 70.0, 0.0, 0.0, -30.0, 0.0)
    src = _write_sample(
        tmp_path / "src" / "PULSETEST.LS", _build_single_cartesian_ls(source_joints)
    )
    out = tmp_path / "out_no_preserve"
    code = main(["convert", str(src), "-o", str(out), "--no-preserve-pulses"])
    captured = capsys.readouterr()
    assert code == 0
    assert "保脉冲换算: 关闭" in captured.out
    assert "超出软限位" not in captured.out

    data = json.loads((out / "conversion_report.json").read_text(encoding="utf-8"))
    assert data["preserve_pulses"] is False
    point = data["files"][0]["points"][0]
    assert point["roundtrip_joint_err_deg"] < 1e-4
    assert max(abs(a - b) for a, b in zip(point["joints_deg"], source_joints)) < 1e-2
    assert max(abs(a - b) for a, b in zip(point["joints_deg"], point["source_joints_deg"])) < 1e-2


def test_preserve_pulses_remaps_existing_joint_point(tmp_path):
    text = _build_sample_ls()
    src = _write_sample(tmp_path / "src" / "TESTSYN1.LS", text)
    expected = remap_joints_preserve_pulses(
        JOINT_A, get_model("210F"), get_model("125L")
    )

    # 默认保脉冲开启：原有关节点两版均按减速比矩阵改写为目标关节角
    report = convert_path(src, tmp_path / "out_remap", ConvertOptions(), write_report=False)
    result = report.files[0].result
    assert result.preserve_pulses is True
    joint_out = parse_ls(result.joint_ls_text)
    target_out = parse_ls(result.target_ls_text)
    gp1_joint = _gp1_of(joint_out, 4)
    gp1_target = _gp1_of(target_out, 4)
    assert gp1_joint.kind == "joint"
    assert gp1_target.kind == "joint"
    assert max(abs(a - b) for a, b in zip(gp1_joint.joints_deg, expected)) < 1e-2
    assert max(abs(a - b) for a, b in zip(gp1_target.joints_deg, expected)) < 1e-2
    point4 = next(item for item in result.points if item.index == 4)
    assert point4.source_joints_deg is not None
    assert max(abs(a - b) for a, b in zip(point4.source_joints_deg, JOINT_A)) < 1e-4
    assert point4.joints_deg is not None
    assert max(abs(a - b) for a, b in zip(point4.joints_deg, expected)) < 1e-4
    assert result.converted_count == 4
    assert result.kept_count == 0

    # 保脉冲开启且转目标笛卡尔版：正解基于目标保脉冲关节角
    options = ConvertOptions(convert_existing_joint_in_target=True)
    report2 = convert_path(src, tmp_path / "out_remap_cart", options, write_report=False)
    result2 = report2.files[0].result
    target_out2 = parse_ls(result2.target_ls_text)
    gp1_target2 = _gp1_of(target_out2, 4)
    assert gp1_target2.kind == "cartesian"
    fk = forward_kinematics(expected, get_model("125L"))
    assert math.dist(gp1_target2.xyz_mm, fk.xyz_mm) < 0.05


# ------- 目录批量模式与报告 -------


def test_directory_batch_skip_recursive_and_reports(tmp_path):
    root = tmp_path / "batch"
    _write_sample(root / "A.LS", _build_sample_ls(uf_cart=0))
    _write_sample(root / "B.LS", _build_sample_ls(uf_cart=0).replace("TESTSYN1", "TESTSYN2"))
    _write_sample(root / "erract.ls", "1: alarm log\r\n/POS\r\n")
    _write_sample(root / "sub" / "C.LS", _build_sample_ls(uf_cart=0))

    # 非递归：跳过日志、忽略子目录
    out_flat = tmp_path / "out_flat"
    flat = convert_path(root, out_flat, ConvertOptions())
    assert flat.total_files == 2
    assert [rec.relative_path for rec in flat.files] == ["A.LS", "B.LS"]
    assert list(flat.skipped_files) == ["erract.ls"]
    assert (out_flat / "joint" / "A.LS").exists()
    assert (out_flat / "125l" / "A.LS").exists()
    assert not (out_flat / "joint" / "sub" / "C.LS").exists()

    # 递归：纳入子目录程序
    out_rec = tmp_path / "out_rec"
    rec = convert_path(root, out_rec, ConvertOptions(), recursive=True)
    assert rec.total_files == 3
    assert [item.relative_path for item in rec.files] == ["A.LS", "B.LS", "sub/C.LS"]
    assert list(rec.skipped_files) == ["erract.ls"]
    assert (out_rec / "joint" / "sub" / "C.LS").exists()
    assert (out_rec / "125l" / "sub" / "C.LS").exists()

    # JSON 报告字段完整
    json_path = out_rec / "conversion_report.json"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    for key in (
        "input_path", "output_dir", "target_model", "file_count", "skipped_count",
        "point_count", "converted_count", "kept_count", "failed_count",
        "warning_count", "error_count", "max_ik_pos_err_mm", "max_ik_rot_err_deg",
        "max_roundtrip_joint_err_deg", "report_json", "report_csv", "files",
        "skipped_files",
    ):
        assert key in data
    assert data["file_count"] == 3
    assert data["skipped_files"] == ["erract.ls"]
    first = data["files"][0]
    for key in (
        "source_path", "relative_path", "prog_name", "encoding", "newline",
        "point_count", "converted_count", "kept_count", "failed_count",
        "max_ik_pos_err_mm", "max_ik_rot_err_deg", "max_roundtrip_joint_err_deg",
        "warnings", "errors", "points", "joint_out", "target_out",
    ):
        assert key in first

    # CSV 为 UTF-8-SIG 编码且字段完整
    csv_path = out_rec / "conversion_report.csv"
    raw = csv_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    rows = list(csv.reader(raw.decode("utf-8-sig").splitlines()))
    assert rows[0] == EXPECTED_CSV_HEADERS
    assert len(rows) == 4
    assert [row[1] for row in rows[1:]] == ["A.LS", "B.LS", "sub/C.LS"]
    assert rows[1][2] == "TESTSYN1"
    assert rows[1][3] == "ascii"
    assert rows[1][4] == "4"


# ------- 告警与 CLI 汇总 -------


def test_l_and_uframe_warnings_visible_in_cli_summary(tmp_path, capsys):
    src = _write_sample(tmp_path / "src" / "TESTSYN1.LS", _build_sample_ls(uf_cart=2))
    out = tmp_path / "out_cli"
    code = main(["convert", str(src), "-o", str(out)])
    captured = capsys.readouterr()
    assert code == 0
    assert "告警条数: 2" in captured.out
    assert "告警明细:" in captured.out
    assert "P[2] 被 L 指令引用" in captured.out
    assert "P[2] 使用非零用户系 UF=2" in captured.out

    # 报告中的告警明细也同步记录
    data = json.loads((out / "conversion_report.json").read_text(encoding="utf-8"))
    assert data["warning_count"] == 2
    warnings = data["files"][0]["warnings"]
    assert any("L 指令引用" in item and "P[2]" in item for item in warnings)
    assert any("UF=2" in item for item in warnings)


def test_cli_verify_and_invalid_input(tmp_path, capsys):
    assert main(["verify"]) == 0
    out = capsys.readouterr().out
    assert "210F" in out
    assert "125L" in out

    missing = tmp_path / "missing.LS"
    code = main(["convert", str(missing), "-o", str(tmp_path / "out_missing")])
    assert code == 1
    assert "转换失败" in capsys.readouterr().err

    not_tp = tmp_path / "erract.ls"
    not_tp.write_bytes(b"1: alarm log\r\n/POS\r\n")
    code = main(["convert", str(not_tp), "-o", str(tmp_path / "out_not_tp")])
    assert code == 1
    assert "转换失败" in capsys.readouterr().err


def test_default_rail_limits_and_cli_override(tmp_path):
    assert ConvertOptions().rail_limits_mm == (-50.0, 3450.0)

    src = _write_sample(tmp_path / "src" / "TESTSYN1.LS", _build_sample_ls())
    code = main(
        [
            "convert", str(src), "-o", str(tmp_path / "out_ok"),
            "--rail-limits", "-40,3425",
        ]
    )
    assert code == 0

    # 状态：下限不小于上限时参数校验直接拒绝
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "convert", str(src), "-o", str(tmp_path / "out_bad"),
                "--rail-limits", "100,50",
            ]
        )
    assert excinfo.value.code != 0


# ------- 超限自动修复流水线 -------


def _build_repair_joint_ls(
    points: list[tuple[tuple[float, ...], str, str]], newline: str = "\r\n"
) -> str:
    """按目标机型意图关节角反向保脉冲构建关节点程序，含 GP3 导轨原值。"""
    src = get_model("210F")
    dst = get_model("125L")
    mn = [
        f'   {i}:{cmd} P[{i}] 100% FINE    ;'
        for i, (_, cmd, _) in enumerate(points, start=1)
    ]
    head = [
        "/PROG  REPAIR01",
        "/ATTR",
        "OWNER\t\t= MNEDITOR;",
        'COMMENT\t\t= "REPAIR";',
        "FILE_NAME\t= REPAIR01;",
        "/MN",
        *mn,
        "/POS",
    ]
    parts: list[str] = [newline.join(head) + newline]
    for i, (target_joints, _, gp3_value) in enumerate(points, start=1):
        source_joints = remap_joints_preserve_pulses(target_joints, dst, src)
        body = format_gp1_joint(0, 1, source_joints, newline=newline)
        parts.append(f'P[{i}]{{{newline}   GP1:{newline}{body}')
        parts.append(
            f"   GP3:{newline}\tUF : 0, UT : 1,\t{newline}"
            f"\tJ1={gp3_value}  mm{newline}" + "};" + newline
        )
    parts.append("/END" + newline)
    return "".join(parts)


def _build_single_cartesian_prog(
    joints_deg: tuple[float, ...], newline: str = "\r\n"
) -> str:
    """由 210F 关节角正解位姿构建无 GP3 的单点笛卡尔程序。"""
    fk = forward_kinematics(joints_deg, get_model("210F"))
    body = format_gp1_cartesian(
        0, 1, fk.xyz_mm, fk.wpr_deg, fk.config.format(), newline=newline
    )
    return (
        f"/PROG  L2POSE{newline}/ATTR{newline}FILE_NAME\t= L2POSE;{newline}/MN{newline}"
        f"   1:J P[1] 100% FINE    ;{newline}/POS{newline}"
        f"P[1]{{{newline}   GP1:{newline}{body}}};{newline}/END{newline}"
    )


def test_auto_repair_l1_turn_continuous_segment_with_linear_point(tmp_path, capsys):
    points = [
        ((-20.0, 20.0, -40.0, 10.0, -50.0, -386.0), "J", "      .011"),
        ((-20.0, 20.0, -40.0, 10.0, -50.0, -350.0), "L", "      .011"),
    ]
    text = _build_repair_joint_ls(points)
    src = _write_sample(tmp_path / "src" / "REPAIR01.LS", text)
    out = tmp_path / "out_turn"
    code = main(["convert", str(src), "-o", str(out)])
    captured = capsys.readouterr().out
    assert code == 0
    assert "超限自动调整: 开启" in captured
    assert "自动调整点数: L1 无损 2, L2 微调 0" in captured
    assert "[L1 自动调整-腕轴解绕]" in captured
    assert "超出软限位" not in captured

    data = json.loads((out / "conversion_report.json").read_text(encoding="utf-8"))
    assert data["auto_repair_limits"] is True
    assert data["repaired_l1_count"] == 2
    assert data["repaired_l2_count"] == 0
    file_data = data["files"][0]
    assert file_data["auto_repair_limits"] is True
    assert file_data["repaired_l1_count"] == 2
    assert file_data["repaired_l2_count"] == 0
    first, second = file_data["points"]
    assert first["repair_level"] == "L1_TURN"
    assert second["repair_level"] == "L1_TURN"
    assert first["joints_deg"][5] == pytest.approx(-26.0, abs=0.05)
    assert second["joints_deg"][5] == pytest.approx(10.0, abs=0.05)
    assert "+360°" in first["repair_detail"]
    assert "无损" in first["repair_detail"]
    assert "随连续段同步解绕" not in first["repair_detail"]
    assert "随连续段同步解绕" in second["repair_detail"]
    assert first["repair_pos_shift_mm"] == pytest.approx(0.0, abs=1e-3)
    assert first["repair_rot_shift_deg"] == pytest.approx(0.0, abs=1e-3)
    assert first["rail_delta_mm"] == 0.0
    assert second["rail_delta_mm"] == 0.0
    assert any("[L1 自动调整-腕轴解绕]" in w for w in first["warnings"])
    assert any("[L1 自动调整-腕轴解绕]" in w for w in second["warnings"])
    assert all("超出软限位" not in w for w in file_data["warnings"])

    rows = list(csv.reader((out / "conversion_report.csv").read_text(encoding="utf-8-sig").splitlines()))
    assert rows[0] == EXPECTED_CSV_HEADERS
    assert rows[1][16] == "2"
    assert rows[1][17] == "0"
    assert rows[1][11] == "2"

    for name in ("joint", "125l"):
        out_text, _ = read_ls_file(out / name / "REPAIR01.LS")
        parsed = parse_ls(out_text)
        assert _gp1_of(parsed, 1).joints_deg[5] == pytest.approx(-26.0, abs=0.03)
        assert _gp1_of(parsed, 2).joints_deg[5] == pytest.approx(10.0, abs=0.03)
        assert check_joint_limits(_gp1_of(parsed, 1).joints_deg, get_model("125L")) == ()
        assert _gp3_blocks(out_text) == _gp3_blocks(text)


@pytest.mark.parametrize("newline", ["\r\n", "\n"])
def test_auto_repair_l1_rail_rewrites_gp3_exactly(tmp_path, newline):
    text = _build_repair_joint_ls(
        [((-20.0, 76.5, -60.0, 10.0, -50.0, 20.0), "J", "   725.515")],
        newline=newline,
    )
    src = _write_sample(tmp_path / "src" / "REPAIR02.LS", text)
    out = tmp_path / "out_rail"
    report = convert_path(src, out, ConvertOptions())
    result = report.files[0].result
    assert report.auto_repair_limits is True
    assert report.total_repaired_l1 == 1
    assert report.total_repaired_l2 == 0
    assert result.repaired_l1_count == 1
    assert result.repaired_l2_count == 0

    point = result.points[0]
    assert point.status == "converted"
    assert point.repair_level == "L1_RAIL"
    assert point.rail_mm is not None
    assert point.rail_delta_mm == pytest.approx(30.777, abs=0.05)
    assert point.rail_mm == pytest.approx(725.515 + point.rail_delta_mm)
    assert point.repair_pos_shift_mm == 0.0
    assert point.repair_rot_shift_deg == 0.0
    assert point.joints_deg is not None
    assert check_joint_limits(point.joints_deg, get_model("125L")) == ()
    assert any("[L1 自动调整-导轨补偿]" in w for w in point.warnings)
    assert all("超出软限位" not in w for w in point.warnings)

    orig = parse_ls(text)
    orig_gp1 = _gp1_of(orig, 1)
    orig_gp3 = orig.points[0].gp3
    assert orig_gp3 is not None and orig_gp3.value_mm == pytest.approx(725.515)
    orig_width = orig_gp3.value_span[1] - orig_gp3.value_span[0]

    for out_text in (result.joint_ls_text, result.target_ls_text):
        if newline == "\r\n":
            assert out_text.count("\n") == out_text.count("\r\n")
            assert out_text.count("\r") == out_text.count("\r\n")
        else:
            assert "\r" not in out_text
        parsed_out = parse_ls(out_text)
        gp1_out = _gp1_of(parsed_out, 1)
        gp3_out = parsed_out.points[0].gp3
        assert gp3_out is not None
        # /POS 头、GP1 到 GP3 数值之间、GP3 数值之后逐字节保留
        assert out_text[:gp1_out.span[0]] == text[:orig_gp1.span[0]]
        assert (
            out_text[gp1_out.span[1]: gp3_out.value_span[0]]
            == text[orig_gp1.span[1]: orig_gp3.value_span[0]]
        )
        assert out_text[gp3_out.value_span[1]:] == text[orig_gp3.value_span[1]:]
        assert gp3_out.value_span[1] - gp3_out.value_span[0] == orig_width
        assert gp3_out.value_mm == pytest.approx(725.515 + point.rail_delta_mm)
        assert gp1_out.joints_deg is not None
        assert gp1_out.joints_deg[1] == pytest.approx(75.496, abs=0.05)
        assert check_joint_limits(gp1_out.joints_deg, get_model("125L")) == ()


def test_auto_repair_l2_pose_fallback_without_rail(tmp_path):
    src_model = get_model("210F")
    dst_model = get_model("125L")
    target_joints = (40.0, 77.0, -40.0, 10.0, -50.0, 20.0)
    source_joints = remap_joints_preserve_pulses(target_joints, dst_model, src_model)
    text = _build_single_cartesian_prog(source_joints)
    src = _write_sample(tmp_path / "src" / "L2POSE.LS", text)
    out = tmp_path / "out_l2"
    report = convert_path(src, out, ConvertOptions())
    result = report.files[0].result
    assert report.auto_repair_limits is True
    assert report.total_repaired_l1 == 0
    assert report.total_repaired_l2 == 1
    assert result.repaired_l2_count == 1

    point = result.points[0]
    assert point.status == "converted"
    assert point.repair_level == "L2_POSE"
    assert point.rail_mm is None
    assert point.rail_delta_mm == 0.0
    assert point.repair_pos_shift_mm == pytest.approx(16.318, abs=0.1)
    assert point.repair_rot_shift_deg == 0.0
    assert point.joints_deg is not None
    assert point.joints_deg[1] == pytest.approx(75.8, abs=0.05)
    assert check_joint_limits(point.joints_deg, dst_model) == ()
    assert len(point.warnings) == 1
    assert "[L2 自动调整-保姿态微调]" in point.warnings[0]
    assert any("法兰偏移" in w for w in point.warnings)

    # 目标笛卡尔点已按微调后位姿改写，姿态保持不变
    fk_before = forward_kinematics(
        remap_joints_preserve_pulses(source_joints, src_model, dst_model), dst_model
    )
    target_out = parse_ls(result.target_ls_text)
    gp1_cart = _gp1_of(target_out, 1)
    assert gp1_cart.kind == "cartesian"
    assert gp1_cart.xyz_mm is not None and gp1_cart.wpr_deg is not None
    assert math.dist(gp1_cart.xyz_mm, fk_before.xyz_mm) == pytest.approx(
        point.repair_pos_shift_mm, abs=0.05
    )
    assert rotation_angle_deg(wpr_to_rot(*gp1_cart.wpr_deg), fk_before.rotation) < 1e-3

    joint_out = parse_ls(result.joint_ls_text)
    gp1_joint = _gp1_of(joint_out, 1)
    assert gp1_joint.kind == "joint"
    assert gp1_joint.joints_deg == pytest.approx(point.joints_deg, abs=0.002)
    assert _gp3_blocks(result.target_ls_text) == _gp3_blocks(text)


def test_l_segment_singularity_auto_wjnt_and_disable(tmp_path, capsys):
    points = [
        ((-20.0, 30.0, -40.0, 0.0, -2.0, 0.0), "J", "      .011"),
        ((-20.0, 30.0, -40.0, 60.0, -3.0, -30.0), "L", "      .011"),
    ]
    text = _build_repair_joint_ls(points)
    src = _write_sample(tmp_path / "src" / "NEARSING.LS", text)
    out = tmp_path / "out_wjnt"
    report = convert_path(src, out, ConvertOptions())
    result = report.files[0].result
    assert result.wjnt_patched_count == 1
    assert report.total_wjnt_patched == 1
    point2 = next(item for item in result.points if item.index == 2)
    assert point2.wjnt_patched is True
    assert point2.min_linear_j5_deg is not None
    assert point2.min_linear_j5_deg < 4.0
    assert point2.risk_level == "LOW"
    assert any(
        "[L段奇异点-已自动补WJNT]" in msg and "SRVO-114" in msg
        for msg in point2.warnings
    )
    assert any("中段最小|J5|=" in msg and "(<4°)" in msg for msg in point2.warnings)
    for out_text in (result.joint_ls_text, result.target_ls_text):
        parsed = parse_ls(out_text)
        line1 = next(line for line in parsed.motion_lines if line.line_no == 1)
        line2 = next(line for line in parsed.motion_lines if line.line_no == 2)
        assert line1.has_wjnt is False
        assert line2.has_wjnt is True
        assert "   2:L P[2] 100% FINE WJNT    ;" in out_text
        assert out_text.count("WJNT") == 1

    data = json.loads((out / "conversion_report.json").read_text(encoding="utf-8"))
    assert data["wjnt_patched_count"] == 1
    assert data["files"][0]["wjnt_patched_count"] == 1
    for key in ("risk_high_count", "risk_medium_count", "risk_low_count"):
        assert key in data and key in data["files"][0]
    point2_data = next(
        item for item in data["files"][0]["points"] if item["index"] == 2
    )
    assert point2_data["wjnt_patched"] is True
    assert point2_data["min_linear_j5_deg"] < 4.0
    assert point2_data["risk_level"] == "LOW"
    assert "scanner_shift_est_mm" in point2_data
    assert "shift_direction" in point2_data
    assert "wrist_shift_mm" in point2_data

    rows = list(
        csv.reader((out / "conversion_report.csv").read_text(encoding="utf-8-sig").splitlines())
    )
    assert rows[0] == EXPECTED_CSV_HEADERS
    assert rows[1][18] == "1"
    assert rows[1][19] == "0"
    assert rows[1][21] == "1"
    assert rows[1][22] == ""

    out_cli = tmp_path / "out_cli_wjnt"
    assert main(["convert", str(src), "-o", str(out_cli)]) == 0
    captured = capsys.readouterr().out
    assert "WJNT 奇异点修复: 1 行" in captured
    assert "风险分级点数: 高风险 0, 中风险 0, 低风险 1" in captured

    out_disabled = tmp_path / "out_no_repair"
    report2 = convert_path(
        src, out_disabled, ConvertOptions(auto_repair_limits=False), write_report=False
    )
    result2 = report2.files[0].result
    assert result2.wjnt_patched_count == 0
    assert result2.risk_high_count == 1
    assert result2.high_risk_points == (2,)
    point2b = next(item for item in result2.points if item.index == 2)
    assert point2b.wjnt_patched is False
    assert point2b.risk_level == "HIGH"
    assert point2b.min_linear_j5_deg is not None and point2b.min_linear_j5_deg < 4.0
    assert any(
        "[L段奇异点预警]" in msg and "SRVO-114" in msg for msg in point2b.warnings
    )
    assert "WJNT" not in result2.joint_ls_text
    assert "WJNT" not in result2.target_ls_text

    out_cli_high = tmp_path / "out_cli_high"
    assert main([
        "convert", str(src), "-o", str(out_cli_high), "--no-auto-repair-limits"
    ]) == 0
    captured = capsys.readouterr().out
    assert "WJNT 奇异点修复: 0 行" in captured
    assert "高风险点号清单:" in captured
    assert "P[2]" in captured


def test_l_segment_rs_world_singularity_auto_wjnt():
    points = [
        ((51.121, 32.441, 3.159, 117.976, -11.253, -130.465), "J", "      .011"),
        ((55.508, 26.991, 12.86, -25.501, -5.139, -86.446), "L", "      .011"),
    ]
    result = convert_ls_text(_build_repair_joint_ls(points), ConvertOptions())
    point2 = next(item for item in result.points if item.index == 2)
    assert result.wjnt_patched_count == 1
    assert point2.wjnt_patched is True
    assert point2.min_linear_j5_deg is not None and point2.min_linear_j5_deg < 4.0
    assert any(
        "[L段奇异点-已自动补WJNT]" in msg
        and "RS WORLD" in msg
        and "SLERP" in msg
        for msg in point2.warnings
    )


def test_l_segment_rs_world_mid_limit_auto_wjnt():
    points = [
        ((-52.14, -26.14, -2.26, 16.58, -72.22, 118.54), "J", "      .011"),
        ((-26.01, -27.58, 35.46, 171.14, -116.54, 82.27), "L", "      .011"),
    ]
    result = convert_ls_text(_build_repair_joint_ls(points), ConvertOptions())
    point2 = next(item for item in result.points if item.index == 2)
    assert result.wjnt_patched_count == 1
    assert point2.wjnt_patched is True
    assert any(
        "[L段中段超限-已自动补WJNT]" in msg and "J5" in msg and "MOTN-017" in msg
        for msg in point2.warnings
    )


def test_l_segment_turn_reversal_auto_wjnt_high():
    points = [
        ((-20.0, 30.0, -40.0, 0.0, -30.0, 0.0), "J", "      .011"),
        ((-20.0, 30.0, -40.0, 60.0, -30.0, 200.0), "L", "      .011"),
    ]
    result = convert_ls_text(_build_repair_joint_ls(points), ConvertOptions())
    point2 = next(item for item in result.points if item.index == 2)
    assert result.wjnt_patched_count == 1
    assert point2.wjnt_patched is True
    assert point2.risk_level == "HIGH"
    assert any(
        "[L段反向绕圈-已自动补WJNT]" in msg and "圈数偏差" in msg
        for msg in point2.warnings
    )


def test_l1_turn_residual_large_jump_marks_high():
    points = [
        ((-20.0, 30.0, -40.0, 10.0, -30.0, 370.0), "J", "      .011"),
        ((-20.0, 30.0, -40.0, 10.0, -30.0, 10.0), "C", "      .011"),
        ((-20.0, 30.0, -40.0, 10.0, -30.0, -10.0), "J", "      .011"),
    ]
    result = convert_ls_text(_build_repair_joint_ls(points), ConvertOptions())
    point1 = next(item for item in result.points if item.index == 1)
    point2 = next(item for item in result.points if item.index == 2)
    point3 = next(item for item in result.points if item.index == 3)
    assert point1.repair_level == "L1_TURN"
    assert point2.repair_level == "L1_TURN"
    assert point1.joints_deg[5] == pytest.approx(10.0, abs=0.05)
    assert point2.joints_deg[5] == pytest.approx(-350.0, abs=0.05)
    assert point3.joints_deg[5] == pytest.approx(-10.0, abs=0.05)
    assert point3.risk_level == "HIGH"
    assert any(
        "[L1切圈大跨度转腕]" in msg and "J6" in msg and "放大至 340.0°" in msg
        for msg in point3.warnings
    )


def test_l1_turn_cut_prefers_large_j_span_over_scan():
    points = [
        ((-20.0, 30.0, -40.0, 10.0, -30.0, 380.0), "J", "      .011"),
        ((-20.0, 30.0, -40.0, 10.0, -30.0, 30.0), "J", "      .011"),
        ((-20.0, 30.0, -40.0, 10.0, -30.0, 32.0), "L", "      .011"),
        ((-20.0, 30.0, -40.0, 10.0, -30.0, 35.0), "L", "      .011"),
    ]
    result = convert_ls_text(_build_repair_joint_ls(points), ConvertOptions())
    by_index = {item.index: item for item in result.points}
    assert by_index[1].joints_deg[5] == pytest.approx(20.0, abs=0.05)
    assert by_index[2].joints_deg[5] == pytest.approx(30.0, abs=0.05)
    assert by_index[3].joints_deg[5] == pytest.approx(32.0, abs=0.05)
    assert by_index[4].joints_deg[5] == pytest.approx(35.0, abs=0.05)
    assert not any(
        "[L1切圈大跨度转腕]" in msg for item in result.points for msg in item.warnings
    )


def test_risk_levels_l1_rail_l1_turn_l2_pose_l2_clamp():
    rail_text = _build_repair_joint_ls(
        [((-20.0, 76.5, -60.0, 10.0, -50.0, 20.0), "J", "   725.515")]
    )
    rail_result = convert_ls_text(rail_text, ConvertOptions())
    rail_point = rail_result.points[0]
    assert rail_point.repair_level == "L1_RAIL"
    assert rail_point.risk_level == "LOW"
    assert rail_point.wrist_shift_mm == pytest.approx(0.0, abs=1e-6)
    assert rail_point.scanner_shift_est_mm == pytest.approx(0.0, abs=1e-6)
    assert rail_point.shift_direction == "腕部与扫描球 0 偏移"
    assert any("扫描球估算偏移 0.0 mm（低风险）" in w for w in rail_point.warnings)
    assert rail_result.risk_low_count == 1

    turn_points = [
        ((-20.0, 20.0, -40.0, 10.0, -50.0, -386.0), "J", "      .011"),
        ((-20.0, 20.0, -40.0, 10.0, -50.0, -370.0), "L", "      .011"),
        ((-20.0, 20.0, -40.0, 10.0, -50.0, -350.0), "L", "      .011"),
        ((-20.0, 20.0, -40.0, 10.0, -50.0, 386.0), "J", "      .011"),
        ((-20.0, 20.0, -40.0, 10.0, -50.0, 370.0), "L", "      .011"),
    ]
    turn_result = convert_ls_text(_build_repair_joint_ls(turn_points), ConvertOptions())
    assert all(item.repair_level == "L1_TURN" for item in turn_result.points)
    assert {item.index: item.risk_level for item in turn_result.points} == {
        1: "LOW", 2: "LOW", 3: "MEDIUM", 4: "MEDIUM", 5: "LOW"
    }
    assert turn_result.risk_medium_count == 2
    assert turn_result.risk_low_count == 3
    assert all(
        item.shift_direction == "腕部与扫描球 0 偏移" for item in turn_result.points
    )

    dst_model = get_model("125L")
    src_model = get_model("210F")
    pose_cases = [
        ((0.0, 76.5, -40.0, 0.0, -30.0, 0.0), "LOW", "低风险"),
        ((0.0, 77.0, -40.0, 0.0, -30.0, 0.0), "MEDIUM", "中风险"),
        ((0.0, 78.0, -40.0, 0.0, -30.0, 0.0), "HIGH", "高风险"),
    ]
    for target_joints, expected_level, label_cn in pose_cases:
        source_joints = remap_joints_preserve_pulses(target_joints, dst_model, src_model)
        pose_result = convert_ls_text(
            _build_single_cartesian_prog(source_joints), ConvertOptions()
        )
        pose_point = pose_result.points[0]
        assert pose_point.repair_level == "L2_POSE"
        assert pose_point.risk_level == expected_level
        if expected_level == "LOW":
            assert pose_point.scanner_shift_est_mm <= 10.0
        elif expected_level == "MEDIUM":
            assert 10.0 < pose_point.scanner_shift_est_mm <= 25.0
        else:
            assert pose_point.scanner_shift_est_mm > 25.0
        assert any(
            "扫描球估算偏移" in w and f"（{label_cn}）" in w for w in pose_point.warnings
        )

    clamp_target = (10.0, 20.0, -40.0, 10.0, 150.0, 20.0)
    clamp_source = remap_joints_preserve_pulses(clamp_target, dst_model, src_model)
    clamp_result = convert_ls_text(
        _build_single_cartesian_prog(clamp_source), ConvertOptions()
    )
    clamp_point = clamp_result.points[0]
    assert clamp_point.repair_level == "L2_CLAMP"
    assert clamp_point.risk_level == "HIGH"
    assert clamp_point.wrist_shift_mm < 1e-6
    assert clamp_point.scanner_shift_est_mm > 100.0
    assert any(
        "扫描球估算偏移" in w and "（高风险）" in w for w in clamp_point.warnings
    )
    assert clamp_result.risk_high_count == 1
    assert clamp_result.high_risk_points == (1,)

    soft_result = convert_ls_text(
        _build_single_cartesian_prog((0.0, 70.0, 0.0, 0.0, -30.0, 0.0)),
        ConvertOptions(auto_repair_limits=False),
    )
    assert soft_result.points[0].risk_level == "HIGH"


# ------- TP 编译集成 -------


def test_emit_tp_single_file_writes_valid_tp(tmp_path):
    src = _write_sample(tmp_path / "src" / "TESTSYN1.LS", _build_sample_ls(uf_cart=0))
    out = tmp_path / "out_tp"
    report = convert_path(src, out, ConvertOptions(), emit_tp=True)
    assert report.emit_tp is True
    assert report.total_tp_compiled == 1
    assert report.total_tp_failed == 0
    rec = report.files[0]
    tp_path = out / "tp" / "TESTSYN1.tp"
    assert Path(rec.tp_out) == tp_path
    assert rec.tp_error is None
    assert tp_path.exists()

    sections = parse_tp_sections(tp_path.read_bytes())
    assert sections["prog_name"] == "TESTSYN1"
    pos_records = sections["pos_records"]
    assert len(pos_records) == 4
    # 状态：GP1+GP3 双组点位组掩码为 1|4=5
    assert all(item.group_mask == 5 for item in pos_records)
    assert sections["mn_lines"][1].startswith("L P[2]")

    tp_bytes, tp_warnings = compile_ls_text_to_tp(
        rec.result.target_ls_text, strict=False
    )
    assert parse_tp_sections(tp_bytes)["prog_name"] == "TESTSYN1"
    assert tp_warnings == ()

    data = json.loads((out / "conversion_report.json").read_text(encoding="utf-8"))
    assert data["emit_tp"] is True
    assert data["rgx_path"] is None
    assert data["tp_compiled_count"] == 1
    assert data["tp_failed_count"] == 0
    assert data["files"][0]["tp_out"] == str(tp_path)
    assert data["files"][0]["tp_warnings"] == []
    assert data["files"][0]["tp_error"] is None

    rows = list(
        csv.reader((out / "conversion_report.csv").read_text(encoding="utf-8-sig").splitlines())
    )
    assert rows[0] == EXPECTED_CSV_HEADERS
    assert rows[1][23] == str(tp_path)
    assert rows[1][24] == "已编译"


def test_emit_tp_batch_directory_with_wjnt_patch(tmp_path):
    root = tmp_path / "batch_tp"
    _write_sample(root / "A.LS", _build_sample_ls(uf_cart=0))
    _write_sample(
        root / "B.LS", _build_sample_ls(uf_cart=0).replace("TESTSYN1", "TESTSYN2")
    )
    _write_sample(root / "erract.ls", "1: alarm log\r\n/POS\r\n")
    points = [
        ((-20.0, 30.0, -40.0, 0.0, -2.0, 0.0), "J", "      .011"),
        ((-20.0, 30.0, -40.0, 60.0, -3.0, -30.0), "L", "      .011"),
    ]
    _write_sample(root / "C.LS", _build_repair_joint_ls(points))

    out = tmp_path / "out_tp_batch"
    report = convert_path(root, out, ConvertOptions(), emit_tp=True)
    assert report.total_files == 3
    assert report.total_tp_compiled == 3
    assert report.total_tp_failed == 0
    for name in ("A.tp", "B.tp", "C.tp"):
        assert (out / "tp" / name).exists()

    wjnt_sections = parse_tp_sections((out / "tp" / "C.tp").read_bytes())
    assert wjnt_sections["prog_name"] == "REPAIR01"
    assert any("WJNT" in line for line in wjnt_sections["mn_lines"])
    assert all(item.group_mask == 5 for item in wjnt_sections["pos_records"])

    data = json.loads((out / "conversion_report.json").read_text(encoding="utf-8"))
    assert data["tp_compiled_count"] == 3
    assert data["tp_failed_count"] == 0
    assert [item["tp_out"] for item in data["files"]] == [
        str(out / "tp" / name) for name in ("A.tp", "B.tp", "C.tp")
    ]

    rows = list(
        csv.reader(
            (out / "conversion_report.csv").read_text(encoding="utf-8-sig").splitlines()
        )
    )
    assert rows[0] == EXPECTED_CSV_HEADERS
    assert [row[1] for row in rows[1:]] == ["A.LS", "B.LS", "C.LS"]
    assert [row[24] for row in rows[1:]] == ["已编译", "已编译", "已编译"]
    assert all(row[23] for row in rows[1:])

    # 状态：目录模式传入 tp_out 与单文件输出一样报参数错误
    with pytest.raises(ValueError):
        convert_path(root, tmp_path / "out_tp_bad", ConvertOptions(), tp_out=tmp_path / "x.tp")


def test_cli_emit_tp_and_tp_out(tmp_path, capsys):
    src = _write_sample(tmp_path / "src" / "TESTSYN1.LS", _build_sample_ls(uf_cart=0))
    out = tmp_path / "out_cli_tp"
    code = main(["convert", str(src), "-o", str(out), "--emit-tp"])
    captured = capsys.readouterr().out
    assert code == 0
    assert "TP 编译: 成功 1 / 失败 0" in captured
    assert (out / "tp" / "TESTSYN1.tp").exists()
    assert parse_tp_sections((out / "tp" / "TESTSYN1.tp").read_bytes())["prog_name"] == "TESTSYN1"

    tp_out = tmp_path / "custom" / "CUSTOM.TP"
    code = main([
        "convert", str(src), "-o", str(tmp_path / "out_cli_tp2"),
        "--emit-tp", "--tp-out", str(tp_out),
    ])
    captured = capsys.readouterr().out
    assert code == 0
    assert "TP 编译: 成功 1 / 失败 0" in captured
    assert tp_out.exists()
    assert parse_tp_sections(tp_out.read_bytes())["prog_name"] == "TESTSYN1"


def test_tp_strict_long_prog_name_records_error(tmp_path, capsys):
    text = _build_sample_ls(uf_cart=0).replace("TESTSYN1", "LONGNAME123")
    src = _write_sample(tmp_path / "src" / "LONGNAME123.LS", text)
    out = tmp_path / "out_strict"
    report = convert_path(src, out, ConvertOptions(), emit_tp=True, tp_strict=True)
    rec = report.files[0]
    assert rec.tp_out is None
    assert rec.tp_error is not None and "LONGNAME123" in rec.tp_error
    assert report.total_tp_compiled == 0
    assert report.total_tp_failed == 1
    assert not (out / "tp" / "LONGNAME123.tp").exists()
    # 状态：TP 编译失败不影响 LS 文本输出
    assert (out / "joint" / "LONGNAME123.LS").exists()

    rows = list(
        csv.reader(
            (out / "conversion_report.csv").read_text(encoding="utf-8-sig").splitlines()
        )
    )
    assert rows[1][23] == ""
    assert rows[1][24].startswith("失败: ")

    loose = convert_path(
        src, tmp_path / "out_loose", ConvertOptions(), emit_tp=True, write_report=False
    )
    assert loose.total_tp_compiled == 1

    code = main([
        "convert", str(src), "-o", str(tmp_path / "out_cli_strict"),
        "--emit-tp", "--tp-strict",
    ])
    captured = capsys.readouterr().out
    assert code == 1
    assert "TP 编译: 成功 0 / 失败 1" in captured
    assert "TP 编译失败" in captured


# ------- 现场真实 .LS 回归（可选：由环境变量指定目录） -------

LIVE_LS_DIR_ENV = "FANUC_LIVE_LS_DIR"


def _live_ls_dir() -> Path:
    """读取可选真实 .LS 目录；未配置或目录为空时跳过用例。"""
    raw = os.environ.get(LIVE_LS_DIR_ENV, "").strip()
    if not raw:  # 状态：未设置环境变量时自动跳过
        pytest.skip(f"未设置 {LIVE_LS_DIR_ENV}，跳过真实 .LS 回归")
    root = Path(raw)
    if not root.exists():  # 状态：目录不存在时自动跳过
        pytest.skip(f"{LIVE_LS_DIR_ENV} 指向的目录不存在: {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".ls")
    if not files:  # 状态：目录内无 .LS 文件时跳过
        pytest.skip(f"{LIVE_LS_DIR_ENV} 目录内未找到 .LS 文件: {root}")
    return root


def test_live_batch_conversion(tmp_path):
    root = _live_ls_dir()
    report = convert_path(root, tmp_path / "out_live", ConvertOptions())
    assert report.total_files >= 1
    assert report.total_failed == 0
    assert report.total_errors == 0


def test_live_ls_format_and_accuracy(tmp_path):
    root = _live_ls_dir()
    checked = 0
    for index, src in enumerate(sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".ls")):
        raw_text, encoding = read_ls_file(src)
        if not is_tp_ls_text(raw_text):  # 状态：非 TP 日志跳过
            continue
        report = convert_path(
            src, tmp_path / f"out_{index}",
            ConvertOptions(preserve_pulses=False), write_report=False,
        )
        result = report.files[0].result
        assert result.encoding == encoding

        pos_orig = re.search(r"(?m)^/POS\b", raw_text).start()
        end_orig = re.search(r"(?m)^/END\b", raw_text).start()
        for out_text in (result.joint_ls_text, result.target_ls_text):
            # 纯 CRLF，无孤立 LF 或 CR
            assert out_text.count("\n") == out_text.count("\r\n")
            assert out_text.count("\r") == out_text.count("\r\n")
            # /POS 之前头部逐字节一致
            pos_out = re.search(r"(?m)^/POS\b", out_text).start()
            assert out_text[:pos_out].encode(encoding) == raw_text[:pos_orig].encode(encoding)
            # /END 之后尾部逐字节一致
            end_out = re.search(r"(?m)^/END\b", out_text).start()
            assert out_text[end_out:].encode(encoding) == raw_text[end_orig:].encode(encoding)
            # GP3 组逐字节保留
            assert _gp3_blocks(out_text) == _gp3_blocks(raw_text)

        # 转换回代关节误差均在容差内
        for point in result.points:
            if point.status == "converted":
                assert point.roundtrip_joint_err_deg < 1e-2
        checked += 1
    assert checked >= 1
