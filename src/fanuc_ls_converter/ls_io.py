"""@File ls_io.py
@Desc FANUC .LS 保格式解析与外科式 GP1 改写器
@Note 仅替换 GP1 主体区间，/PROG、/ATTR、/APPL、/MN、GP3 等其它段逐字节保留
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

# ------- 常量与正则 -------

_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_POINT_OPEN_RE = re.compile(r'(?m)^[ \t]*P\[(\d+)(?:\s*:\s*"([^"]*)")?\s*\]\s*\{')
_POINT_CLOSE_RE = re.compile(r"(?m)^[ \t]*\};")
_GP_LABEL_RE = re.compile(r"(?m)^[ \t]*(GP(\d+)):")
_GP1_LABEL_RE = re.compile(r"(?m)^[ \t]*GP1:[ \t]*(?:\r?\n)?")
_GP3_LABEL_RE = re.compile(r"(?m)^[ \t]*GP3:[ \t]*(?:\r?\n)?")
_GP3_J1_RE = re.compile(rf"(\bJ1\s*=)([ \t]*{_NUM})([ \t]*(mm|deg))")
_GP_BODY_END_RE = re.compile(r"(?m)^[ \t]*(?:GP\d+:|};)")
_MOTION_LINE_RE = re.compile(r"(?m)^[ \t]*(\d+)\s*:\s*([JLC])\s+([^\r\n]*)")
_WJNT_RE = re.compile(r"\bWJNT\b", re.IGNORECASE)

# ------- 数据结构 -------


@dataclass(frozen=True)
class GP1Block:
    """单个点的 GP1 组主体区间与解析结果。"""

    span: tuple[int, int]
    kind: str
    uf: int | None
    ut: int | None
    xyz_mm: tuple[float, float, float] | None
    wpr_deg: tuple[float, float, float] | None
    config_str: str | None
    joints_deg: tuple[float, float, float, float, float, float] | None
    ext_axis_mm: float | None
    ext_axis_label: str | None


@dataclass(frozen=True)
class GP3Block:
    """单个点的 GP3 组主体区间与 J1 外部轴解析结果。"""

    span: tuple[int, int]
    value_span: tuple[int, int]
    value_mm: float | None
    unit: str | None


@dataclass(frozen=True)
class PointBlock:
    """单个 P[n] 点位块。"""

    index: int
    comment: str | None
    span: tuple[int, int]
    gp1: GP1Block | None
    other_groups: tuple[str, ...]
    gp3: GP3Block | None = None


@dataclass(frozen=True)
class MotionLine:
    """单条 J/L/C 运动行在全文中的位置与目标点信息。"""

    line_no: int
    cmd: str
    point_index: int
    span: tuple[int, int]
    semicolon_pos: int
    has_wjnt: bool


@dataclass(frozen=True)
class LSProgram:
    """整份 FANUC .LS 程序的解析结果。"""

    prog_name: str
    file_name_attr: str | None
    newline: str
    encoding: str
    raw_text: str
    pos_span: tuple[int, int]
    mn_order: tuple[int, ...]
    point_motions: dict[int, tuple[str, ...]]
    points: tuple[PointBlock, ...]
    motion_lines: tuple[MotionLine, ...] = ()


# ------- 文件读写 -------


def read_ls_file(path: Path) -> tuple[str, str]:
    """按原始字节读取，依次尝试 ascii、utf-8、gb18030 解码。"""
    data = Path(path).read_bytes()
    for enc in ("ascii", "utf-8", "gb18030"):  # 状态：按编码优先级逐个严格解码
        try:
            return (data.decode(enc), enc)
        except UnicodeDecodeError:
            continue
    return (data.decode("gb18030", errors="replace"), "gb18030")  # 状态：全部失败时容错兜底


def write_ls_file(path: Path, text: str, encoding: str = "ascii") -> None:
    """自动建父目录并按原始换行写入，不做换行二次转换。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(text.encode(encoding))


def is_tp_ls_text(text: str) -> bool:
    """判断是否为含 /PROG 与 /POS 段的 TP 程序，用于过滤系统日志。"""
    has_prog = re.search(r"(?m)^/PROG\b", text) is not None  # 状态：缺 /PROG 视为非 TP
    has_pos = re.search(r"(?m)^/POS\b", text) is not None  # 状态：缺 /POS 视为非 TP
    return has_prog and has_pos


# ------- 数值格式 -------


def fanuc_num(value: float, width: int = 10) -> str:
    """与真机控制器一致的 3 位小数格式，去前导零并右对齐。"""
    val = float(value)
    if abs(val) < 5e-4:  # 状态：按 3 位小数归零，避免出现负零
        core = ".000"
    else:
        raw = f"{val:.3f}"
        neg = raw.startswith("-")
        if neg:
            raw = raw[1:]
        if raw.startswith("0."):
            raw = raw[1:]
        if raw in ("0.000", "000"):  # 状态：舍入后为零统一去掉符号
            core = ".000"
        else:
            core = ("-" if neg else "") + raw
    return core.rjust(width)


# ------- GP1 解析 -------


def _find_num(pattern: str, body: str) -> float | None:
    """按正则提取单个浮点数。"""
    match = re.search(pattern, body)
    if match is None:  # 状态：字段缺失返回 None
        return None
    return float(match.group(1))


def _parse_gp1(span: tuple[int, int], body: str) -> GP1Block:
    """解析 GP1 主体文本，识别笛卡尔、关节与未初始化三类。"""
    uf_match = re.search(r"\bUF\s*:\s*(\d+)", body)
    ut_match = re.search(r"\bUT\s*:\s*(\d+)", body)
    uf = int(uf_match.group(1)) if uf_match else None
    ut = int(ut_match.group(1)) if ut_match else None

    ext_axis_mm: float | None = None
    ext_axis_label: str | None = None
    e1_match = re.search(rf"\bE1\s*=\s*({_NUM})\s*mm", body)
    j7_match = re.search(rf"\bJ7\s*=\s*({_NUM})\s*(?:deg|mm)", body)
    if e1_match is not None:  # 状态：优先识别 E1 外部轴
        ext_axis_mm = float(e1_match.group(1))
        ext_axis_label = "E1"
    elif j7_match is not None:  # 状态：兼容 J7 写法
        ext_axis_mm = float(j7_match.group(1))
        ext_axis_label = "J7"

    uninit = "********" in body  # 状态：星号占位视为未初始化

    joint_matches = [
        re.search(rf"\bJ{i}\s*=\s*({_NUM})\s*deg", body) for i in range(1, 7)
    ]
    joints_deg: tuple[float, float, float, float, float, float] | None = None
    if all(item is not None for item in joint_matches):
        joints_deg = tuple(float(item.group(1)) for item in joint_matches)  # type: ignore[union-attr]

    config_match = re.search(r"CONFIG\s*:\s*'([^']*)'", body)
    xyz_vals = [_find_num(rf"\b{axis}\s*=\s*({_NUM})\s*mm", body) for axis in "XYZ"]
    wpr_vals = [_find_num(rf"\b{axis}\s*=\s*({_NUM})\s*deg", body) for axis in "WPR"]
    xyz_mm: tuple[float, float, float] | None = None
    wpr_deg: tuple[float, float, float] | None = None
    if all(v is not None for v in xyz_vals):
        xyz_mm = (float(xyz_vals[0]), float(xyz_vals[1]), float(xyz_vals[2]))  # type: ignore[arg-type]
    if all(v is not None for v in wpr_vals):
        wpr_deg = (float(wpr_vals[0]), float(wpr_vals[1]), float(wpr_vals[2]))  # type: ignore[arg-type]

    kind = "uninitialized"
    if not uninit and joints_deg is not None:  # 状态：J1..J6 齐全判为关节点
        kind = "joint"
    elif not uninit and config_match is not None and xyz_mm is not None and wpr_deg is not None:  # 状态：位姿齐全判为笛卡尔点
        kind = "cartesian"
    if kind == "joint":  # 状态：关节点无需保留笛卡尔字段
        xyz_mm = None
        wpr_deg = None
        config_match = None

    return GP1Block(
        span=span,
        kind=kind,
        uf=uf,
        ut=ut,
        xyz_mm=xyz_mm,
        wpr_deg=wpr_deg,
        config_str=config_match.group(1) if config_match is not None else None,
        joints_deg=joints_deg if kind == "joint" else None,
        ext_axis_mm=ext_axis_mm,
        ext_axis_label=ext_axis_label,
    )


def _parse_gp3(index: int, block: str, abs_start: int) -> GP3Block | None:
    """解析 GP3 主体中的 J1 外部轴数值与单位，未命中返回 None。"""
    label_match = _GP3_LABEL_RE.search(block)
    if label_match is None:  # 状态：无 GP3 组直接返回
        return None
    body_start = label_match.end()
    end_match = _GP_BODY_END_RE.search(block, body_start)
    body_end = end_match.start() if end_match is not None else len(block)
    body = block[body_start:body_end]
    num_match = _GP3_J1_RE.search(body)
    if num_match is None:  # 状态：GP3 中未匹配到 J1 数值
        return None
    unit = num_match.group(4)
    value_mm = float(num_match.group(2)) if unit == "mm" else None
    return GP3Block(
        span=(abs_start + body_start, abs_start + body_end),
        value_span=(
            abs_start + body_start + num_match.start(2),
            abs_start + body_start + num_match.end(2),
        ),
        value_mm=value_mm,
        unit=unit,
    )


def _parse_point(index: int, comment: str | None, block: str, abs_start: int) -> PointBlock:
    """解析单个点位块内的 GP1、GP3 与其它运动组。"""
    groups = _GP_LABEL_RE.findall(block)
    other_groups = tuple(name for name, _ in groups if name != "GP1")  # 状态：只记录其它运动组名

    gp1_match = _GP1_LABEL_RE.search(block)
    gp1: GP1Block | None = None
    if gp1_match is not None:  # 状态：无 GP1 时保持为 None
        body_start = gp1_match.end()
        end_match = _GP_BODY_END_RE.search(block, body_start)
        body_end = end_match.start() if end_match is not None else len(block)
        body = block[body_start:body_end]
        span = (abs_start + body_start, abs_start + body_end)
        gp1 = _parse_gp1(span, body)

    gp3 = _parse_gp3(index, block, abs_start)

    return PointBlock(
        index=index,
        comment=comment,
        span=(abs_start, abs_start + len(block)),
        gp1=gp1,
        other_groups=other_groups,
        gp3=gp3,
    )


# ------- 程序解析 -------


def _parse_mn(
    text: str,
) -> tuple[tuple[int, ...], dict[int, tuple[str, ...]], tuple[MotionLine, ...]]:
    """提取 /MN 中的运动点顺序、指令类型与逐条运动行定位信息。"""
    mn_match = re.search(r"(?m)^/MN[ \t]*(?:\r?\n)?", text)
    if mn_match is None:  # 状态：无 /MN 段直接返回空
        return ((), {}, ())
    body_start = mn_match.end()
    rest = text[body_start:]
    next_sec = re.search(r"(?m)^/[A-Z]", rest)
    body_len = next_sec.start() if next_sec is not None else len(rest)
    body = rest[:body_len]

    order: list[int] = []
    seen: set[int] = set()
    motions: dict[int, tuple[str, ...]] = {}
    motion_lines: list[MotionLine] = []
    for match in _MOTION_LINE_RE.finditer(body):
        line_text = match.group(0)
        cmd = match.group(2)
        refs = re.findall(r"P\[(\d+)(?::[^\]]*)?\]", match.group(3))
        for raw_idx in refs:
            idx = int(raw_idx)
            if idx not in seen:  # 状态：首次出现决定运动顺序
                seen.add(idx)
                order.append(idx)
            existing = motions.get(idx, ())
            if cmd not in existing:  # 状态：同类指令去重
                motions[idx] = existing + (cmd,)
        if not refs:  # 状态：PR[n] 等无 P[n] 目标的行不记入 motion_lines
            continue
        local_semicolon = line_text.find(";")
        line_start = body_start + match.start()
        motion_lines.append(
            MotionLine(
                line_no=int(match.group(1)),
                cmd=cmd,
                point_index=int(refs[-1]),
                span=(line_start, body_start + match.end()),
                semicolon_pos=(
                    line_start + local_semicolon if local_semicolon >= 0 else -1
                ),
                has_wjnt=bool(_WJNT_RE.search(line_text)),
            )
        )
    return (tuple(order), motions, tuple(motion_lines))


def parse_ls(text: str, *, encoding: str = "ascii") -> LSProgram:
    """解析 FANUC .LS 文本，定位每个点位 GP1 主体区间并提取运动顺序。"""
    newline = "\r\n" if "\r\n" in text else "\n"

    prog_match = re.search(r"(?m)^/PROG[ \t]+(\S+)", text)
    prog_name = prog_match.group(1) if prog_match is not None else ""

    file_name_match = re.search(r"(?m)^FILE_NAME[ \t]*=[ \t]*([^;\r\n]*);", text)
    file_name_attr: str | None = None
    if file_name_match is not None:  # 状态：空 FILE_NAME 记为 None
        value = file_name_match.group(1).strip()
        file_name_attr = value if value else None

    mn_order, point_motions, motion_lines = _parse_mn(text)

    pos_match = re.search(r"(?m)^/POS[ \t]*(?:\r?\n)?", text)
    points: list[PointBlock] = []
    pos_span = (0, 0)
    if pos_match is not None:  # 状态：存在 /POS 段才解析点位
        pos_body_start = pos_match.end()
        tail = text[pos_body_start:]
        end_match = re.search(r"(?m)^/END\b", tail)
        pos_body_end = pos_body_start + end_match.start() if end_match is not None else len(text)
        pos_span = (pos_match.start(), pos_body_end)
        pos_body = text[pos_body_start:pos_body_end]
        for open_match in _POINT_OPEN_RE.finditer(pos_body):
            close_match = _POINT_CLOSE_RE.search(pos_body, open_match.end())
            if close_match is None:  # 状态：块未闭合则跳过
                continue
            block = pos_body[open_match.start(): close_match.end()]
            points.append(
                _parse_point(
                    int(open_match.group(1)),
                    open_match.group(2),
                    block,
                    pos_body_start + open_match.start(),
                )
            )

    return LSProgram(
        prog_name=prog_name,
        file_name_attr=file_name_attr,
        newline=newline,
        encoding=encoding,
        raw_text=text,
        pos_span=pos_span,
        mn_order=mn_order,
        point_motions=point_motions,
        points=tuple(points),
        motion_lines=motion_lines,
    )


# ------- GP1 格式化 -------


def format_gp1_joint(
    uf: int,
    ut: int,
    joints_deg: Sequence[float],
    *,
    newline: str = "\r\n",
    ext_axis_mm: float | None = None,
    ext_axis_label: str = "J7",
) -> str:
    """生成与 FANUC 控制器字节一致的关节版 GP1 主体。"""
    j = [fanuc_num(v) for v in joints_deg]
    text = (
        f"\tUF : {uf}, UT : {ut},\t{newline}"
        f"\tJ1={j[0]} deg,\tJ2={j[1]} deg,\tJ3={j[2]} deg,{newline}"
        f"\tJ4={j[3]} deg,\tJ5={j[4]} deg,\tJ6={j[5]} deg"
    )
    if ext_axis_mm is not None:  # 状态：带外部轴时追加一行
        text += f",{newline}\t{ext_axis_label}={fanuc_num(ext_axis_mm)}  mm"
    return text + newline


def format_gp1_cartesian(
    uf: int,
    ut: int,
    xyz_mm: Sequence[float],
    wpr_deg: Sequence[float],
    config_str: str,
    *,
    newline: str = "\r\n",
    ext_axis_mm: float | None = None,
) -> str:
    """生成与 FANUC 控制器字节一致的笛卡尔版 GP1 主体。"""
    x, y, z = (fanuc_num(v) for v in xyz_mm)
    w, p, r = (fanuc_num(v) for v in wpr_deg)
    text = (
        f"\tUF : {uf}, UT : {ut},\t\tCONFIG : '{config_str}',{newline}"
        f"\tX ={x}  mm,\tY ={y}  mm,\tZ ={z}  mm,{newline}"
        f"\tW ={w} deg,\tP ={p} deg,\tR ={r} deg"
    )
    if ext_axis_mm is not None:  # 状态：带外部轴时追加一行
        text += f",{newline}\tE1={fanuc_num(ext_axis_mm)}  mm"
    return text + newline


# ------- 外科式替换 -------


def patch_motion_line_wjnt(
    text: str, line: MotionLine
) -> tuple[tuple[int, int], str] | None:
    """在运动行分号前插入 WJNT，保留原有行尾对齐空格。"""
    if line.has_wjnt or line.semicolon_pos < 0:  # 状态：已有 WJNT 或无分号时幂等跳过
        return None
    pos = line.semicolon_pos
    while pos > 0 and text[pos - 1] in " \t":  # 状态：回退跳过行尾空白定位插入点
        pos -= 1
    return ((pos, pos), " WJNT")


def apply_replacements(
    text: str,
    replacements: Sequence[tuple[tuple[int, int], str]],
    *,
    sync_filename: bool = False,
    prog_name: str | None = None,
) -> str:
    """按 span 逆序替换，未指定区间保持逐字节不变。"""
    items: list[tuple[int, int, str]] = []
    for (start, end), new_text in replacements:
        if start < 0 or end < start or end > len(text):  # 状态：非法区间直接报错
            raise ValueError(f"非法替换区间: ({start}, {end}) 文本长度 {len(text)}")
        items.append((start, end, new_text))
    if sync_filename and prog_name:  # 状态：按需同步 FILE_NAME 属性
        name_match = re.search(r"(?m)^(FILE_NAME[ \t]*=[ \t]*)([^;\r\n]*)(;)", text)
        if name_match is not None:
            items.append((name_match.start(2), name_match.end(2), prog_name))
    items.sort(key=lambda item: (item[0], item[1]), reverse=True)
    out = text
    for start, end, new_text in items:
        out = out[:start] + new_text + out[end:]
    return out
