"""ls_io.py 单元测试：数值格式、GP1 格式字节一致、解析与保格式替换。"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from fanuc_ls_converter.ls_io import (
    GP3Block,
    MotionLine,
    apply_replacements,
    fanuc_num,
    format_gp1_cartesian,
    format_gp1_joint,
    is_tp_ls_text,
    parse_ls,
    patch_motion_line_wjnt,
    read_ls_file,
    write_ls_file,
)

SAMPLE_LINES = [
    "/PROG  SAMPLE01",
    "/ATTR",
    "OWNER\t\t= MNEDITOR;",
    'COMMENT\t\t= "SAMPLE";',
    "FILE_NAME\t= OLDNAME;",
    "/MN",
    '   1:J P[1:"HOME"] 100% FINE    ;',
    "   2:L P[2:HOME] 1000mm/sec FINE    ;",
    "   3:J P[3] 100% FINE    ;",
    "   4:J P[4] 100% FINE    ;",
    "/POS",
    'P[1:"HOME"]{',
    "   GP1:",
    "\tUF : 0, UT : 1,\t",
    "\tJ1=      .000 deg,\tJ2=      .000 deg,\tJ3=      .000 deg,",
    "\tJ4=      .000 deg,\tJ5=   -30.000 deg,\tJ6=      .000 deg",
    "   GP3:",
    "\tUF : 0, UT : 1,\t",
    "\tJ1=      .011  mm",
    "};",
    "P[2]{",
    "   GP1:",
    "\tUF : 0, UT : 1,\t\tCONFIG : 'N U T, 0, 0, 0',",
    "\tX =  1795.520  mm,\tY =      .020  mm,\tZ =  1182.485  mm,",
    "\tW =   180.000 deg,\tP =   -59.999 deg,\tR =      .000 deg,",
    "\tE1=   123.456  mm",
    "   GP3:",
    "\tUF : 0, UT : 1,\t",
    "\tJ1=   725.515  mm",
    "};",
    "P[3]{",
    "   GP1:",
    "\tUF : 0, UT : 1,\t",
    "\tJ1=     -.260 deg,\tJ2=    63.887 deg,\tJ3=   -26.013 deg,",
    "\tJ4=    -3.254 deg,\tJ5=    -3.995 deg,\tJ6=     3.377 deg,",
    "\tJ7=    45.000  mm",
    "   GP3:",
    "\tUF : 0, UT : 1,\t",
    "\tJ1=      .026  mm",
    "};",
    "P[4]{",
    "   GP1:",
    "\tUF : 0, UT : 1,\t",
    "\t********",
    "   GP3:",
    "\tUF : 0, UT : 1,\t",
    "\tJ1=      .000  mm",
    "};",
    "/END",
    "",
]


def build_sample_ls(newline: str = "\r\n") -> str:
    return newline.join(SAMPLE_LINES)


def _gp3_blocks(text: str) -> list[str]:
    return re.findall(r"   GP3:\r?\n.*?\r?\n\};", text, re.S)


# ------- 数值格式 -------


def test_fanuc_num_formats():
    assert fanuc_num(0.0) == "      .000"
    assert fanuc_num(-0.0) == "      .000"
    assert fanuc_num(-0.0001) == "      .000"
    assert fanuc_num(0.0001) == "      .000"
    assert fanuc_num(0.5) == "      .500"
    assert fanuc_num(-0.5) == "     -.500"
    assert fanuc_num(1.5) == "     1.500"
    assert fanuc_num(-1.5) == "    -1.500"
    assert fanuc_num(180.0) == "   180.000"
    assert fanuc_num(-180.0) == "  -180.000"
    assert fanuc_num(1795.52) == "  1795.520"
    assert fanuc_num(-1933.135) == " -1933.135"
    assert fanuc_num(12.3456) == "    12.346"
    assert fanuc_num(-12.3456) == "   -12.346"
    assert fanuc_num(124.9999) == "   125.000"
    assert fanuc_num(1234567.89) == "1234567.890"
    assert fanuc_num(1.5, width=8) == "   1.500"


# ------- GP1 格式字节一致 -------


def test_format_gp1_joint_matches_controller():
    # 控制器真机关节点 GP1 区间示例
    expected = (
        "   GP1:\r\n"
        "\tUF : 0, UT : 1,\t\r\n"
        "\tJ1=     -.260 deg,\tJ2=    63.887 deg,\tJ3=   -26.013 deg,\r\n"
        "\tJ4=    -3.254 deg,\tJ5=    -3.995 deg,\tJ6=     3.377 deg\r\n"
        "   GP3:"
    )
    joints = (-0.260, 63.887, -26.013, -3.254, -3.995, 3.377)
    text = "   GP1:\r\n" + format_gp1_joint(0, 1, joints) + "   GP3:"
    assert text == expected


def test_format_gp1_joint_with_ext_axis_and_lf():
    text = format_gp1_joint(
        2, 3, (1.0, 2.0, 3.0, 4.0, -5.0, 6.0), newline="\n",
        ext_axis_mm=45.0, ext_axis_label="J7",
    )
    assert text == (
        "\tUF : 2, UT : 3,\t\n"
        "\tJ1=     1.000 deg,\tJ2=     2.000 deg,\tJ3=     3.000 deg,\n"
        "\tJ4=     4.000 deg,\tJ5=    -5.000 deg,\tJ6=     6.000 deg,\n"
        "\tJ7=    45.000  mm\n"
    )


def test_format_gp1_cartesian_matches_controller():
    # 控制器真机笛卡尔点 GP1 区间示例（W=+180 边界）
    expected_boundary = (
        "   GP1:\r\n"
        "\tUF : 0, UT : 1,\t\tCONFIG : 'N U T, 0, 0, 0',\r\n"
        "\tX =  1795.520  mm,\tY =      .020  mm,\tZ =  1182.485  mm,\r\n"
        "\tW =   180.000 deg,\tP =   -59.999 deg,\tR =      .000 deg\r\n"
        "   GP3:"
    )
    text_boundary = (
        "   GP1:\r\n"
        + format_gp1_cartesian(
            0, 1, (1795.520, 0.020, 1182.485), (180.000, -59.999, 0.0),
            "N U T, 0, 0, 0",
        )
        + "   GP3:"
    )
    assert text_boundary == expected_boundary

    # 控制器真机笛卡尔点 GP1 区间示例
    expected_sample = (
        "   GP1:\r\n"
        "\tUF : 0, UT : 1,\t\tCONFIG : 'N U T, 0, 0, 0',\r\n"
        "\tX =  -657.166  mm,\tY = -1933.135  mm,\tZ =   130.813  mm,\r\n"
        "\tW =  -138.471 deg,\tP =   -18.967 deg,\tR =  -149.156 deg\r\n"
        "   GP3:"
    )
    text_sample = (
        "   GP1:\r\n"
        + format_gp1_cartesian(
            0, 1, (-657.166, -1933.135, 130.813), (-138.471, -18.967, -149.156),
            "N U T, 0, 0, 0",
        )
        + "   GP3:"
    )
    assert text_sample == expected_sample


def test_format_gp1_cartesian_with_ext_axis():
    text = format_gp1_cartesian(
        0, 1, (1795.520, 0.020, 1182.485), (180.0, -59.999, 0.0),
        "N U T, 0, 0, 0", newline="\n", ext_axis_mm=123.456,
    )
    assert text.endswith(",\n\tE1=   123.456  mm\n")


# ------- 解析与替换 -------


@pytest.mark.parametrize("newline", ["\r\n", "\n"])
def test_parse_ls_full_features(newline):
    text = build_sample_ls(newline)
    program = parse_ls(text, encoding="ascii")

    assert program.prog_name == "SAMPLE01"
    assert program.file_name_attr == "OLDNAME"
    assert program.newline == newline
    assert program.mn_order == (1, 2, 3, 4)
    assert program.point_motions[1] == ("J",)
    assert program.point_motions[2] == ("L",)
    assert program.point_motions[3] == ("J",)
    assert program.point_motions[4] == ("J",)

    assert [p.index for p in program.points] == [1, 2, 3, 4]
    assert program.points[0].comment == "HOME"
    assert program.points[1].comment is None
    assert all(p.other_groups == ("GP3",) for p in program.points)
    assert [p.gp1.kind for p in program.points] == [
        "joint", "cartesian", "joint", "uninitialized"
    ]

    p1 = program.points[0].gp1
    assert p1.joints_deg == (0.0, 0.0, 0.0, 0.0, -30.0, 0.0)
    assert p1.xyz_mm is None and p1.config_str is None

    p2 = program.points[1].gp1
    assert p2.xyz_mm == pytest.approx((1795.520, 0.020, 1182.485))
    assert p2.wpr_deg == pytest.approx((180.000, -59.999, 0.0))
    assert p2.config_str == "N U T, 0, 0, 0"
    assert p2.ext_axis_mm == pytest.approx(123.456)
    assert p2.ext_axis_label == "E1"

    p3 = program.points[2].gp1
    assert p3.joints_deg == pytest.approx(
        (-0.260, 63.887, -26.013, -3.254, -3.995, 3.377)
    )
    assert p3.ext_axis_mm == pytest.approx(45.0)
    assert p3.ext_axis_label == "J7"

    p4 = program.points[3].gp1
    assert p4.kind == "uninitialized"
    assert p4.joints_deg is None


@pytest.mark.parametrize("newline", ["\r\n", "\n"])
def test_apply_replacements_preserves_gp3_and_newlines(newline):
    text = build_sample_ls(newline)
    program = parse_ls(text)
    p2 = program.points[1]
    assert p2.gp1 is not None

    new_body = format_gp1_cartesian(
        2, 1, (1800.0, 10.0, 1200.0), (179.0, -60.0, 1.0),
        "N U T, 0, 1, 0", newline=newline, ext_axis_mm=123.456,
    )
    out = apply_replacements(text, [(p2.gp1.span, new_body)])

    assert out[: p2.gp1.span[0]] == text[: p2.gp1.span[0]]
    assert out[p2.gp1.span[0] + len(new_body):] == text[p2.gp1.span[1]:]
    assert _gp3_blocks(out) == _gp3_blocks(text)
    if newline == "\r\n":
        assert out.count("\n") == out.count("\r\n")
    else:
        assert "\r" not in out

    parsed = parse_ls(out)
    gp1 = parsed.points[1].gp1
    assert gp1.uf == 2 and gp1.ut == 1
    assert gp1.xyz_mm == pytest.approx((1800.0, 10.0, 1200.0))
    assert gp1.wpr_deg == pytest.approx((179.0, -60.0, 1.0))
    assert gp1.config_str == "N U T, 0, 1, 0"
    assert gp1.ext_axis_mm == pytest.approx(123.456)


def test_apply_replacements_sync_filename():
    text = build_sample_ls()
    unchanged = apply_replacements(text, [])
    assert unchanged == text
    assert parse_ls(unchanged).file_name_attr == "OLDNAME"

    synced = apply_replacements(text, [], sync_filename=True, prog_name="NEWPROG")
    assert "FILE_NAME\t= NEWPROG;" in synced
    assert parse_ls(synced).file_name_attr == "NEWPROG"


def test_gb18030_chinese_comment_roundtrip(tmp_path: Path):
    text = build_sample_ls().replace('"SAMPLE"', '"中文程序注释"')
    src = tmp_path / "GBK.LS"
    write_ls_file(src, text, encoding="gb18030")

    decoded, encoding = read_ls_file(src)
    assert encoding == "gb18030"
    assert decoded == text
    assert "中文程序注释" in decoded

    program = parse_ls(decoded, encoding=encoding)
    assert program.encoding == "gb18030"
    out = apply_replacements(
        decoded, [], sync_filename=True, prog_name="NEWPROG"
    )
    assert "中文程序注释" in out
    assert parse_ls(out).file_name_attr == "NEWPROG"


def test_is_tp_ls_text_filters_logs():
    assert is_tp_ls_text(build_sample_ls()) is True
    assert is_tp_ls_text(build_sample_ls("\n")) is True
    assert is_tp_ls_text("1: alarm log\n/POS\n") is False
    assert is_tp_ls_text("/PROG  LOG\n1: alarm log\n") is False
    assert is_tp_ls_text("erract log without sections\n") is False


# ------- GP3 解析与外科式替换 -------


def test_parse_ls_gp3_blocks():
    text = build_sample_ls("\r\n")
    program = parse_ls(text)
    assert all(isinstance(p.gp3, GP3Block) for p in program.points)

    gp3_1 = program.points[0].gp3
    assert gp3_1.value_mm == pytest.approx(0.011)
    assert gp3_1.unit == "mm"
    assert text[gp3_1.value_span[0]: gp3_1.value_span[1]] == "      .011"
    assert text[gp3_1.span[0]: gp3_1.span[1]].startswith("\tUF : 0, UT : 1,\t")

    gp3_2 = program.points[1].gp3
    assert gp3_2.value_mm == pytest.approx(725.515)
    assert text[gp3_2.value_span[0]: gp3_2.value_span[1]] == "   725.515"
    assert text[gp3_2.span[0]: gp3_2.span[1]].endswith("  mm\r\n")

    assert program.points[2].gp3.value_mm == pytest.approx(0.026)
    assert program.points[3].gp3.value_mm == pytest.approx(0.0)
    assert program.points[3].gp3.unit == "mm"


def test_parse_motion_lines_fields_and_patch_wjnt():
    nl = "\r\n"
    mn_lines = [
        '   1:J P[1:"HOME"] 100% FINE    ;',
        "   2:L P[1] 1000mm/sec FINE    ;",
        "   3:C P[1] P[2] 500mm/sec FINE    ;",
        "   4:L PR[9] 1000mm/sec FINE    ;",
        "   5:L P[2] 2000mm/sec FINE WJNT    ;",
        "   6:L P[2] 2000mm/sec FINE    ;",
    ]
    text = nl.join(
        [
            "/PROG  MOTION01",
            "/ATTR",
            'COMMENT\t\t= "M";',
            "/MN",
            *mn_lines,
            "/POS",
            '/END',
            "",
        ]
    )
    program = parse_ls(text, encoding="ascii")
    assert len(program.motion_lines) == 5
    assert [line.line_no for line in program.motion_lines] == [1, 2, 3, 5, 6]
    assert [line.cmd for line in program.motion_lines] == ["J", "L", "C", "L", "L"]
    assert [line.point_index for line in program.motion_lines] == [1, 1, 2, 2, 2]
    for line in program.motion_lines:
        raw = text[line.span[0]: line.span[1]]
        assert "\r" not in raw and "\n" not in raw
        assert text[line.semicolon_pos] == ";"
        assert raw.endswith(";")
        assert line.has_wjnt is ("WJNT" in raw)

    line2 = program.motion_lines[1]
    wjnt_line = program.motion_lines[3]
    line6 = program.motion_lines[4]
    assert wjnt_line.has_wjnt is True
    assert patch_motion_line_wjnt(text, wjnt_line) is None  # 已有 WJNT 幂等跳过
    patch = patch_motion_line_wjnt(text, line2)
    assert patch is not None
    assert patch[0] == (patch[0][0], patch[0][0])
    patched = apply_replacements(text, [patch])
    assert "   2:L P[1] 1000mm/sec FINE WJNT    ;" in patched
    assert patched.count("\r\n") == text.count("\r\n")
    assert patched.count("\n") == text.count("\r\n")
    assert parse_ls(patched).motion_lines[1].has_wjnt is True
    patch6 = patch_motion_line_wjnt(text, line6)
    assert patch6 is not None
    assert "   6:L P[2] 2000mm/sec FINE WJNT    ;" in apply_replacements(text, [patch6])

    manual_no_semicolon = MotionLine(
        line_no=7,
        cmd="L",
        point_index=2,
        span=(0, 10),
        semicolon_pos=-1,
        has_wjnt=False,
    )
    assert patch_motion_line_wjnt(text, manual_no_semicolon) is None


def test_patch_motion_line_wjnt_spec_example():
    line_text = "  50:L P[34] 2000mm/sec FINE    ;"
    text = "/MN\r\n" + line_text + "\r\n/POS\r\n"
    program = parse_ls(text)
    line = program.motion_lines[0]
    assert line.line_no == 50
    assert line.cmd == "L"
    assert line.point_index == 34
    patch = patch_motion_line_wjnt(text, line)
    assert patch is not None
    out = apply_replacements(text, [patch])
    assert "  50:L P[34] 2000mm/sec FINE WJNT    ;\r\n" in out


def test_parse_gp3_deg_unit_has_no_mm_value():
    text = build_sample_ls().replace("J1=   725.515  mm", "J1=   725.515 deg")
    gp3 = parse_ls(text).points[1].gp3
    assert gp3.value_mm is None
    assert gp3.unit == "deg"


@pytest.mark.parametrize("newline", ["\r\n", "\n"])
def test_gp3_value_span_surgical_replacement_keeps_bytes(newline):
    text = build_sample_ls(newline)
    program = parse_ls(text)
    gp3 = program.points[1].gp3
    assert gp3 is not None
    start, end = gp3.value_span
    width = end - start
    new_value = fanuc_num(755.515, width=width)
    assert len(new_value) == width

    out = apply_replacements(text, [(gp3.value_span, new_value)])
    assert out[:start] == text[:start]
    assert out[start + len(new_value):] == text[end:]
    assert out[start: start + len(new_value)] == new_value
    assert out.count("\n") == out.count(newline)
    if newline == "\r\n":
        assert out.count("\r\n") == out.count("\n")
    else:
        assert "\r" not in out

    parsed = parse_ls(out)
    assert parsed.points[1].gp3.value_mm == pytest.approx(755.515)
    assert parsed.points[0].gp3.value_mm == pytest.approx(0.011)
    assert parsed.points[2].gp3.value_mm == pytest.approx(0.026)
    assert parsed.points[3].gp3.value_mm == pytest.approx(0.0)
