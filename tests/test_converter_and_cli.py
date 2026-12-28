"""converter 与 cli 端到端测试：合成样本、报告、告警与现场真实 .LS 回归。"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from pathlib import Path

import pytest

from fanuc_ls_converter import (
    ConvertOptions,
    convert_path,
    forward_kinematics,
    get_model,
    main,
    parse_ls,
    read_ls_file,
    remap_joints_preserve_pulses,
)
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
    code = main(["convert", str(src), "-o", str(out)])
    captured = capsys.readouterr()
    assert code == 0
    assert "保脉冲换算: 开启" in captured.out
    assert "超出软限位" in captured.out

    data = json.loads((out / "conversion_report.json").read_text(encoding="utf-8"))
    assert data["preserve_pulses"] is True
    assert data["files"][0]["preserve_pulses"] is True
    assert data["failed_count"] == 0
    point = data["files"][0]["points"][0]
    assert point["status"] == "converted"
    assert point["roundtrip_joint_err_deg"] < 1e-4
    assert point["source_joints_deg"] is not None
    assert point["joints_deg"] is not None
    expected = remap_joints_preserve_pulses(
        source_joints, get_model("210F"), get_model("125L")
    )
    assert max(abs(a - b) for a, b in zip(point["joints_deg"], expected)) < 1e-2
    assert any("125L J2" in msg and "超出软限位" in msg for msg in point["warnings"])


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
