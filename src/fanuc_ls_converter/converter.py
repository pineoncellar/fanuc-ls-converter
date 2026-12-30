"""@File converter.py
@Desc 单文件与批量目录 FANUC .LS 跨机型转换引擎，输出关节版与目标机型笛卡尔版
@Note 按 /MN 运动顺序处理点位并维护前一关节角，转换结果附带 JSON 与 CSV 报告
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from fanuc_ls2tp import (
    CompileError,
    RgxProfile,
    compile_ls_to_tp,
    default_site_profile,
    load_rgx_profile,
)

from .kinematics import (
    DEFAULT_RAIL_LIMITS_MM,
    FanucConfig,
    KinematicsError,
    RobotModel,
    analyze_linear_segment_singularity,
    check_joint_limits,
    estimate_scanner_shift_mm,
    convert_cartesian_pose,
    forward_kinematics,
    get_model,
    inverse_kinematics,
    remap_joints_preserve_pulses,
    repair_pose_limits,
    rotation_angle_deg,
    unwind_wrist_axis_sequence,
)
from .ls_io import (
    GP1Block,
    GP3Block,
    PointBlock,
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

# ------- TP 编译集成 -------


def compile_ls_text_to_tp(
    ls_text: str,
    *,
    profile: RgxProfile | None = None,
    rgx_path: Path | None = None,
    strict: bool = False,
) -> tuple[bytes, tuple[str, ...]]:
    """将 .LS 文本编译为二进制 .TP，返回字节与告警元组。"""
    if profile is not None:  # 状态：优先使用调用方传入的配置
        used_profile = profile
    elif rgx_path is not None:  # 状态：未传配置时按给定 .rgx 文件解析
        used_profile = load_rgx_profile(rgx_path)
    else:  # 状态：均未提供时使用内置 125L+GP3 站点配置
        used_profile = default_site_profile()
    tp_bytes, report = compile_ls_to_tp(ls_text, used_profile, strict=strict)
    return tp_bytes, tuple(report.warnings)


# ------- 配置与报告结构 -------


@dataclass(frozen=True)
class ConvertOptions:
    """转换参数选项。"""

    source_model: str = "210F"
    target_model: str = "125L"
    source_d4_mm: float | None = None
    source_d6_mm: float | None = None
    target_d4_mm: float | None = None
    target_d6_mm: float | None = None
    uframe_xyzwpr: tuple[float, ...] | None = None
    utool_xyzwpr: tuple[float, ...] | None = None
    convert_existing_joint_in_target: bool = False
    preserve_pulses: bool = True
    sync_filename: bool = False
    max_ik_pos_err_mm: float = 0.05
    max_ik_rot_err_deg: float = 0.01
    max_roundtrip_joint_err_deg: float = 0.01
    auto_repair_limits: bool = True
    rail_axis_sign: float = 1.0
    rail_limits_mm: tuple[float, float] = DEFAULT_RAIL_LIMITS_MM


@dataclass(frozen=True)
class PointReport:
    """单个点位的转换明细。"""

    index: int
    kind: str
    comment: str | None
    status: str
    motions: tuple[str, ...]
    uf: int | None
    ut: int | None
    source_config: str | None
    target_config: str | None
    config_changed: bool
    singular: bool
    ik_pos_err_mm: float | None
    ik_rot_err_deg: float | None
    roundtrip_joint_err_deg: float | None
    joints_deg: tuple[float, float, float, float, float, float] | None
    target_xyz_mm: tuple[float, float, float] | None
    target_wpr_deg: tuple[float, float, float] | None
    source_joints_deg: tuple[float, float, float, float, float, float] | None = None
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    repair_level: str | None = None
    repair_detail: str | None = None
    repair_pos_shift_mm: float = 0.0
    repair_rot_shift_deg: float = 0.0
    rail_mm: float | None = None
    rail_delta_mm: float = 0.0
    risk_level: str = "NONE"
    wrist_shift_mm: float = 0.0
    scanner_shift_est_mm: float = 0.0
    shift_direction: str | None = None
    wjnt_patched: bool = False
    min_linear_j5_deg: float | None = None

    def to_dict(self) -> dict[str, object]:
        """转为可 JSON 序列化字典。"""
        return {
            "index": self.index,
            "kind": self.kind,
            "comment": self.comment,
            "status": self.status,
            "motions": list(self.motions),
            "uf": self.uf,
            "ut": self.ut,
            "source_config": self.source_config,
            "target_config": self.target_config,
            "config_changed": self.config_changed,
            "singular": self.singular,
            "ik_pos_err_mm": self.ik_pos_err_mm,
            "ik_rot_err_deg": self.ik_rot_err_deg,
            "roundtrip_joint_err_deg": self.roundtrip_joint_err_deg,
            "joints_deg": list(self.joints_deg) if self.joints_deg is not None else None,
            "source_joints_deg": (
                list(self.source_joints_deg) if self.source_joints_deg is not None else None
            ),
            "target_xyz_mm": list(self.target_xyz_mm) if self.target_xyz_mm is not None else None,
            "target_wpr_deg": list(self.target_wpr_deg) if self.target_wpr_deg is not None else None,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "repair_level": self.repair_level,
            "repair_detail": self.repair_detail,
            "repair_pos_shift_mm": self.repair_pos_shift_mm,
            "repair_rot_shift_deg": self.repair_rot_shift_deg,
            "rail_mm": self.rail_mm,
            "rail_delta_mm": self.rail_delta_mm,
            "risk_level": self.risk_level,
            "wrist_shift_mm": self.wrist_shift_mm,
            "scanner_shift_est_mm": self.scanner_shift_est_mm,
            "shift_direction": self.shift_direction,
            "wjnt_patched": self.wjnt_patched,
            "min_linear_j5_deg": self.min_linear_j5_deg,
        }


@dataclass(frozen=True)
class FileConversionResult:
    """单个文件的转换结果，含两版 .LS 文本与统计。"""

    source_label: str
    prog_name: str
    encoding: str
    newline: str
    point_count: int
    converted_count: int
    kept_count: int
    failed_count: int
    max_ik_pos_err_mm: float
    max_ik_rot_err_deg: float
    max_roundtrip_joint_err_deg: float
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    points: tuple[PointReport, ...]
    joint_ls_text: str
    target_ls_text: str
    preserve_pulses: bool = False
    repaired_l1_count: int = 0
    repaired_l2_count: int = 0
    auto_repair_limits: bool = False
    risk_high_count: int = 0
    risk_medium_count: int = 0
    risk_low_count: int = 0
    high_risk_points: tuple[int, ...] = ()
    wjnt_patched_count: int = 0

    def to_dict(self) -> dict[str, object]:
        """转为报告字典，不包含完整文本正文。"""
        return {
            "source_label": self.source_label,
            "preserve_pulses": self.preserve_pulses,
            "auto_repair_limits": self.auto_repair_limits,
            "repaired_l1_count": self.repaired_l1_count,
            "repaired_l2_count": self.repaired_l2_count,
            "risk_high_count": self.risk_high_count,
            "risk_medium_count": self.risk_medium_count,
            "risk_low_count": self.risk_low_count,
            "high_risk_points": list(self.high_risk_points),
            "wjnt_patched_count": self.wjnt_patched_count,
            "prog_name": self.prog_name,
            "encoding": self.encoding,
            "newline": "CRLF" if self.newline == "\r\n" else "LF",
            "point_count": self.point_count,
            "converted_count": self.converted_count,
            "kept_count": self.kept_count,
            "failed_count": self.failed_count,
            "max_ik_pos_err_mm": self.max_ik_pos_err_mm,
            "max_ik_rot_err_deg": self.max_ik_rot_err_deg,
            "max_roundtrip_joint_err_deg": self.max_roundtrip_joint_err_deg,
            "warning_count": len(self.warnings),
            "warnings": list(self.warnings),
            "error_count": len(self.errors),
            "errors": list(self.errors),
            "points": [item.to_dict() for item in self.points],
        }


@dataclass(frozen=True)
class FileConversionRecord:
    """批量报告中的单文件记录。"""

    source_path: str
    relative_path: str
    result: FileConversionResult
    joint_out: str | None
    target_out: str | None
    tp_out: str | None = None
    tp_warnings: tuple[str, ...] = ()
    tp_error: str | None = None

    def to_dict(self) -> dict[str, object]:
        """转为报告字典。"""
        data: dict[str, object] = {
            "source_path": self.source_path,
            "relative_path": self.relative_path,
            "joint_out": self.joint_out,
            "target_out": self.target_out,
            "tp_out": self.tp_out,
            "tp_warnings": list(self.tp_warnings),
            "tp_error": self.tp_error,
        }
        data.update(self.result.to_dict())
        return data


@dataclass(frozen=True)
class BatchConversionReport:
    """单文件或目录批处理汇总报告。"""

    input_path: str
    output_dir: str
    target_model: str
    files: tuple[FileConversionRecord, ...]
    skipped_files: tuple[str, ...]
    report_json: str | None = None
    report_csv: str | None = None
    preserve_pulses: bool = False
    auto_repair_limits: bool = False
    emit_tp: bool = False
    rgx_path: str | None = None

    @property
    def total_files(self) -> int:
        """成功处理文件数。"""
        return len(self.files)

    @property
    def total_points(self) -> int:
        """点位总数。"""
        return sum(rec.result.point_count for rec in self.files)

    @property
    def total_converted(self) -> int:
        """成功转换点数。"""
        return sum(rec.result.converted_count for rec in self.files)

    @property
    def total_kept(self) -> int:
        """原样保留点数。"""
        return sum(rec.result.kept_count for rec in self.files)

    @property
    def total_failed(self) -> int:
        """失败点数。"""
        return sum(rec.result.failed_count for rec in self.files)

    @property
    def total_warnings(self) -> int:
        """告警条数。"""
        return sum(len(rec.result.warnings) for rec in self.files)

    @property
    def total_repaired_l1(self) -> int:
        """L1 无损修复点数。"""
        return sum(rec.result.repaired_l1_count for rec in self.files)

    @property
    def total_repaired_l2(self) -> int:
        """L2 微调修复点数。"""
        return sum(rec.result.repaired_l2_count for rec in self.files)

    @property
    def total_risk_high(self) -> int:
        """高风险点数。"""
        return sum(rec.result.risk_high_count for rec in self.files)

    @property
    def total_risk_medium(self) -> int:
        """中风险点数。"""
        return sum(rec.result.risk_medium_count for rec in self.files)

    @property
    def total_risk_low(self) -> int:
        """低风险点数。"""
        return sum(rec.result.risk_low_count for rec in self.files)

    @property
    def total_wjnt_patched(self) -> int:
        """WJNT 奇异点修复行数。"""
        return sum(rec.result.wjnt_patched_count for rec in self.files)

    @property
    def total_errors(self) -> int:
        """错误条数。"""
        return sum(len(rec.result.errors) for rec in self.files)

    @property
    def total_tp_compiled(self) -> int:
        """TP 编译成功文件数。"""
        return sum(1 for rec in self.files if rec.tp_out is not None)

    @property
    def total_tp_failed(self) -> int:
        """TP 编译失败文件数。"""
        return sum(1 for rec in self.files if rec.tp_error is not None)

    @property
    def max_ik_pos_err_mm(self) -> float:
        """全部文件最大 IK 位置误差。"""
        return max((rec.result.max_ik_pos_err_mm for rec in self.files), default=0.0)

    @property
    def max_ik_rot_err_deg(self) -> float:
        """全部文件最大 IK 姿态误差。"""
        return max((rec.result.max_ik_rot_err_deg for rec in self.files), default=0.0)

    @property
    def max_roundtrip_joint_err_deg(self) -> float:
        """全部文件最大回代关节误差。"""
        return max((rec.result.max_roundtrip_joint_err_deg for rec in self.files), default=0.0)

    def to_dict(self) -> dict[str, object]:
        """转为报告字典。"""
        return {
            "input_path": self.input_path,
            "output_dir": self.output_dir,
            "target_model": self.target_model,
            "preserve_pulses": self.preserve_pulses,
            "auto_repair_limits": self.auto_repair_limits,
            "repaired_l1_count": self.total_repaired_l1,
            "repaired_l2_count": self.total_repaired_l2,
            "risk_high_count": self.total_risk_high,
            "risk_medium_count": self.total_risk_medium,
            "risk_low_count": self.total_risk_low,
            "wjnt_patched_count": self.total_wjnt_patched,
            "file_count": self.total_files,
            "skipped_count": len(self.skipped_files),
            "point_count": self.total_points,
            "converted_count": self.total_converted,
            "kept_count": self.total_kept,
            "failed_count": self.total_failed,
            "warning_count": self.total_warnings,
            "error_count": self.total_errors,
            "max_ik_pos_err_mm": self.max_ik_pos_err_mm,
            "max_ik_rot_err_deg": self.max_ik_rot_err_deg,
            "max_roundtrip_joint_err_deg": self.max_roundtrip_joint_err_deg,
            "emit_tp": self.emit_tp,
            "rgx_path": self.rgx_path,
            "tp_compiled_count": self.total_tp_compiled,
            "tp_failed_count": self.total_tp_failed,
            "report_json": self.report_json,
            "report_csv": self.report_csv,
            "files": [rec.to_dict() for rec in self.files],
            "skipped_files": list(self.skipped_files),
        }


# ------- 单文件文本转换 -------


def _ordered_points(program_points: tuple[PointBlock, ...], mn_order: tuple[int, ...]) -> list[PointBlock]:
    """按 /MN 运动顺序优先、其余按 P[n] 升序返回点位列表。"""
    by_index: dict[int, PointBlock] = {}
    for point in program_points:
        by_index[point.index] = point
    ordered: list[PointBlock] = []
    used: set[int] = set()
    for idx in mn_order:
        if idx in by_index and idx not in used:  # 状态：仅取 /POS 中实际存在的点
            used.add(idx)
            ordered.append(by_index[idx])
    for idx in sorted(by_index):
        if idx not in used:  # 状态：未被 /MN 引用的点补在后面
            used.add(idx)
            ordered.append(by_index[idx])
    return ordered


def _roundtrip_err_deg(a: Sequence[float], b: Sequence[float]) -> float:
    """按 360 度取模比较两组关节角的最大偏差。"""
    worst = 0.0
    for va, vb in zip(a, b):
        diff = abs(((float(va) - float(vb) + 180.0) % 360.0) - 180.0)
        worst = max(worst, diff)
    return float(worst)


def _should_remap_joints(
    options: ConvertOptions,
    source_model: RobotModel,
    target_model: RobotModel,
) -> bool:
    """判断是否启用跨机型保脉冲关节点重映射。"""
    return (
        options.preserve_pulses
        and source_model.name != target_model.name
        and source_model.interaction_rad_per_pulse is not None
        and target_model.interaction_rad_per_pulse is not None
    )


# 风险等级排序与中文标签
RISK_LEVEL_RANK: dict[str, int] = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}
RISK_LEVEL_LABELS: dict[str, str] = {
    "NONE": "无",
    "LOW": "低风险",
    "MEDIUM": "中风险",
    "HIGH": "高风险",
}

# 自动修复等级优先级与告警标签
_REPAIR_LEVEL_RANK = {"L1_TURN": 1, "L1_RAIL": 2, "L2_POSE": 3, "L2_CLAMP": 4}
_REPAIR_TAG = {
    "L1_TURN": "[L1 自动调整-腕轴解绕]",
    "L1_RAIL": "[L1 自动调整-导轨补偿]",
    "L2_POSE": "[L2 自动调整-保姿态微调]",
    "L2_CLAMP": "[L2 自动调整-关节钳制]",
}


@dataclass
class _PointState:
    """单点转换中间状态，供两阶段流水线与自动修复复用。"""

    idx: int
    point: PointBlock
    gp1: GP1Block | None
    gp3: GP3Block | None
    motions: tuple[str, ...]
    kind: str
    uf: int | None
    ut: int | None
    status: str = "kept"
    source_joints: tuple[float, float, float, float, float, float] | None = None
    target_joints: tuple[float, float, float, float, float, float] | None = None
    xyz_mm: tuple[float, float, float] | None = None
    wpr_deg: tuple[float, float, float] | None = None
    source_config: str | None = None
    target_config: str | None = None
    config_changed: bool = False
    singular: bool = False
    ik_pos_err_mm: float | None = None
    ik_rot_err_deg: float | None = None
    roundtrip_joint_err_deg: float | None = None
    base_warnings: list[str] = field(default_factory=list)
    limit_warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    rewrite_joint: bool = False
    rewrite_target: bool = False
    target_is_cartesian: bool = False
    ext_axis_mm: float | None = None
    ext_axis_label: str = "J7"
    ref_wpr: tuple[float, float, float] | None = None
    src_cfg: FanucConfig | None = None
    rail_source: str | None = None
    rail_mm: float | None = None
    rail_delta_mm: float = 0.0
    turn_shifts: dict[int, int] = field(default_factory=dict)
    repair_level: str | None = None
    repair_detail: str | None = None
    repair_pos_shift_mm: float = 0.0
    repair_rot_shift_deg: float = 0.0
    initial_target_joints: tuple[float, float, float, float, float, float] | None = None
    wrist_shift_mm: float = 0.0
    scanner_shift_est_mm: float = 0.0
    radial_out_mm: float = 0.0
    dz_mm: float = 0.0
    shift_direction: str | None = None
    risk_level: str = "NONE"
    risk_warnings: list[str] = field(default_factory=list)
    wjnt_patched: bool = False
    min_linear_j5_deg: float | None = None


def _merge_risk(state: _PointState, level: str) -> None:
    """按等级排序合并单点风险，只升不降。"""
    if RISK_LEVEL_RANK.get(level, 0) > RISK_LEVEL_RANK.get(state.risk_level, 0):
        state.risk_level = level


def _describe_shift_direction(
    wrist_shift_mm: float,
    scanner_shift_mm: float,
    radial_out_mm: float,
    dz_mm: float,
) -> str:
    """生成髃部与扫描球位移的简明中文方向描述。"""
    if wrist_shift_mm < 0.05 and scanner_shift_mm < 0.05:  # 状态：无实质位移
        return "腕部与扫描球 0 偏移"
    if radial_out_mm < -1e-9:  # 状态：向底座回缩
        radial_text = f"向底座回缩 {-radial_out_mm:.1f}mm"
    elif radial_out_mm > 1e-9:  # 状态：朝车身外推
        radial_text = f"朝车身外推 {radial_out_mm:.1f}mm"
    else:
        radial_text = "径向 0.0mm"
    if dz_mm > 1e-9:  # 状态：抬高
        dz_text = f"抬高 {dz_mm:.1f}mm"
    elif dz_mm < -1e-9:  # 状态：压低
        dz_text = f"压低 {-dz_mm:.1f}mm"
    else:
        dz_text = "高度 0.0mm"
    return f"{radial_text} / {dz_text}"


def convert_ls_text(
    text: str,
    options: ConvertOptions = ConvertOptions(),
    *,
    encoding: str = "ascii",
    source_label: str = "<memory>",
) -> FileConversionResult:
    """转换单份 .LS 文本，生成关节版与目标机型笛卡尔版。"""
    program = parse_ls(text, encoding=encoding)
    source_model = get_model(
        options.source_model,
        d4_override=options.source_d4_mm,
        d6_override=options.source_d6_mm,
    )
    target_model = get_model(
        options.target_model,
        d4_override=options.target_d4_mm,
        d6_override=options.target_d6_mm,
    )
    nl = program.newline

    states: list[_PointState] = []
    prev_joints_deg: tuple[float, float, float, float, float, float] | None = None

    # ------- 阶段一：逐点原始逆解/保脉冲映射/正解/误差校验 -------
    for point in _ordered_points(program.points, program.mn_order):
        idx = point.index
        gp1 = point.gp1
        gp3 = point.gp3
        motions = program.point_motions.get(idx, ())
        state = _PointState(
            idx=idx, point=point, gp1=gp1, gp3=gp3, motions=motions,
            kind=gp1.kind if gp1 is not None else "uninitialized",
            uf=gp1.uf if gp1 is not None else None,
            ut=gp1.ut if gp1 is not None else None,
        )
        if gp3 is not None and gp3.value_mm is not None:  # 状态：GP3 优先作为外部导轨来源
            state.rail_source = "gp3"
            state.rail_mm = float(gp3.value_mm)
        elif gp1 is not None and gp1.ext_axis_mm is not None and gp1.ext_axis_label == "E1":
            state.rail_source = "gp1_e1"
            state.rail_mm = float(gp1.ext_axis_mm)
        states.append(state)

        if gp1 is None:  # 状态：无 GP1 组整块原样保留
            state.base_warnings.append(f"P[{idx}] 缺少 GP1 组，已原样保留")
            continue

        if gp1.kind == "uninitialized":  # 状态：未初始化点位两版均保留并告警
            state.source_config = gp1.config_str
            state.target_joints = gp1.joints_deg
            state.base_warnings.append(f"P[{idx}] GP1 为未初始化状态，已原样保留")
            continue
        if gp1.kind == "joint":  # 状态：关节点更新前一关节角
            state.ext_axis_mm = gp1.ext_axis_mm
            state.ext_axis_label = gp1.ext_axis_label or "J7"
            joints = gp1.joints_deg
            if joints is not None:
                prev_joints_deg = joints
            if joints is not None and _should_remap_joints(options, source_model, target_model):
                # 状态：保脉冲开启且跨机型，按减速比与轴耦合矩阵重映射原有关节点
                target_joints = remap_joints_preserve_pulses(joints, source_model, target_model)
                state.source_joints = joints
                state.target_joints = target_joints
                state.rewrite_joint = True
                state.rewrite_target = True
                state.limit_warnings = list(check_joint_limits(target_joints, target_model))
                state.status = "converted"
                if options.convert_existing_joint_in_target:  # 状态：目标版用重映射后关节角正解
                    try:
                        fk = forward_kinematics(
                            target_joints,
                            target_model,
                            uframe_xyzwpr=options.uframe_xyzwpr,
                            utool_xyzwpr=options.utool_xyzwpr,
                        )
                        state.target_is_cartesian = True
                        state.target_config = fk.config.format()
                        state.xyz_mm = fk.xyz_mm
                        state.wpr_deg = fk.wpr_deg
                    except Exception as exc:  # 状态：关节点正解失败记错误
                        state.rewrite_target = False
                        state.status = "failed"
                        state.errors.append(f"P[{idx}] 关节点转笛卡尔失败: {exc}")
            elif options.convert_existing_joint_in_target and joints is not None:
                state.source_joints = joints
                state.target_joints = joints
                state.target_is_cartesian = True
                state.rewrite_target = True
                try:
                    fk = forward_kinematics(
                        joints,
                        target_model,
                        uframe_xyzwpr=options.uframe_xyzwpr,
                        utool_xyzwpr=options.utool_xyzwpr,
                    )
                    state.target_config = fk.config.format()
                    state.xyz_mm = fk.xyz_mm
                    state.wpr_deg = fk.wpr_deg
                    state.status = "converted"
                except Exception as exc:  # 状态：关节点正解失败记错误
                    state.rewrite_target = False
                    state.status = "failed"
                    state.errors.append(f"P[{idx}] 关节点转笛卡尔失败: {exc}")
            else:  # 状态：默认关节点两版均原样保留
                state.source_joints = joints
                state.target_joints = joints
            continue

        # 笛卡尔点位转换
        state.source_config = gp1.config_str
        state.ext_axis_mm = gp1.ext_axis_mm
        state.ext_axis_label = gp1.ext_axis_label or "J7"
        if gp1.uf not in (None, 0) and options.uframe_xyzwpr is None:  # 状态：非零用户系提醒
            state.base_warnings.append(
                f"P[{idx}] 使用非零用户系 UF={gp1.uf}，未提供 --uframe 时按 UF0 处理"
            )
        if "L" in motions or "C" in motions:  # 状态：关节版含 L/C 引用提醒
            cmd_text = "/".join(m for m in motions if m in ("L", "C"))
            state.base_warnings.append(
                f"P[{idx}] 被 {cmd_text} 指令引用，关节版 LS 含该引用点，"
                f"请确认目标控制器行为或优先使用 {options.target_model} 笛卡尔版"
            )
        if gp1.xyz_mm is None or gp1.wpr_deg is None or gp1.config_str is None:
            state.base_warnings.append(f"P[{idx}] 笛卡尔字段不完整，已原样保留")
            continue

        try:
            converted = convert_cartesian_pose(
                gp1.xyz_mm,
                gp1.wpr_deg,
                gp1.config_str,
                source_model,
                target_model,
                uframe_xyzwpr=options.uframe_xyzwpr,
                utool_xyzwpr=options.utool_xyzwpr,
                prev_joints_deg=prev_joints_deg,
                preserve_pulses=options.preserve_pulses,
            )
        except Exception as exc:  # 状态：逆解异常直接记为该点失败
            state.status = "failed"
            state.errors.append(f"P[{idx}] 位姿转换异常: {exc}")
            continue

        state.source_joints = converted.source_joints_deg
        state.target_joints = converted.joints_deg
        state.source_config = converted.source_config.format()
        state.target_config = converted.target_config.format()
        state.xyz_mm = converted.target_xyz_mm
        state.wpr_deg = converted.target_wpr_deg
        state.config_changed = converted.config_changed
        state.singular = converted.singular
        state.ik_pos_err_mm = converted.ik_pos_err_mm
        state.ik_rot_err_deg = converted.ik_rot_err_deg
        state.roundtrip_joint_err_deg = converted.roundtrip_joint_err_deg
        state.ref_wpr = (
            float(gp1.wpr_deg[0]), float(gp1.wpr_deg[1]), float(gp1.wpr_deg[2])
        )
        state.src_cfg = converted.source_config
        state.limit_warnings = list(check_joint_limits(converted.joints_deg, target_model))

        threshold_ok = (
            converted.ik_pos_err_mm <= options.max_ik_pos_err_mm
            and converted.ik_rot_err_deg <= options.max_ik_rot_err_deg
            and converted.roundtrip_joint_err_deg <= options.max_roundtrip_joint_err_deg
        )
        if not threshold_ok:  # 状态：任一误差超阈值视为该点失败
            state.status = "failed"
            state.errors.append(
                f"P[{idx}] 误差超阈值: pos={converted.ik_pos_err_mm:.6f}mm, "
                f"rot={converted.ik_rot_err_deg:.6f}deg, "
                f"roundtrip={converted.roundtrip_joint_err_deg:.6f}deg"
            )
            continue

        prev_joints_deg = converted.source_joints_deg
        state.status = "converted"
        state.target_is_cartesian = True
        state.rewrite_joint = True
        state.rewrite_target = True

    # ------- 阶段二：超限自动分级修复 L1_TURN -> L1_RAIL -> L2 -------
    repaired_l1_count = 0
    repaired_l2_count = 0
    for s in states:  # 状态：修复前保存目标机型初始关节角
        if s.target_joints is not None and len(s.target_joints) == 6:
            s.initial_target_joints = tuple(s.target_joints)
    candidates = [
        s for s in states
        if s.status == "converted"
        and s.target_joints is not None
        and len(s.target_joints) == 6
    ]
    if options.auto_repair_limits:
        if candidates:  # 状态：L1 腕轴连续段整体解绕
            linear_flags = [bool("L" in s.motions or "C" in s.motions) for s in candidates]
            for axis in (3, 5):
                lo, hi = target_model.limits_deg[axis]
                vals = [float(s.target_joints[axis]) for s in candidates]
                shifts = unwind_wrist_axis_sequence(vals, linear_flags, lo_deg=lo, hi_deg=hi)
                for s, shift in zip(candidates, shifts):
                    if shift != 0:
                        s.turn_shifts[axis] = int(shift)
            for s in candidates:
                if not s.turn_shifts:
                    continue
                old_joints = s.target_joints
                new_vals = list(old_joints)
                parts: list[str] = []
                for axis in sorted(s.turn_shifts):
                    shift = s.turn_shifts[axis]
                    before = float(old_joints[axis])
                    after = before + 360.0 * shift
                    new_vals[axis] = after
                    parts.append(
                        f"J{axis + 1} {before:.3f}° -> {after:.3f}° "
                        f"({int(round(360.0 * shift)):+d}°)"
                    )
                s.target_joints = (
                    new_vals[0], new_vals[1], new_vals[2],
                    new_vals[3], new_vals[4], new_vals[5],
                )
                fk_before = forward_kinematics(
                    old_joints,
                    target_model,
                    uframe_xyzwpr=options.uframe_xyzwpr,
                    utool_xyzwpr=options.utool_xyzwpr,
                    reference_wpr=s.ref_wpr,
                )
                fk_after = forward_kinematics(
                    s.target_joints,
                    target_model,
                    uframe_xyzwpr=options.uframe_xyzwpr,
                    utool_xyzwpr=options.utool_xyzwpr,
                    reference_wpr=s.ref_wpr,
                )
                ik_after = inverse_kinematics(
                    fk_after.xyz_mm,
                    fk_after.wpr_deg,
                    fk_after.config,
                    target_model,
                    uframe_xyzwpr=options.uframe_xyzwpr,
                    utool_xyzwpr=options.utool_xyzwpr,
                    prev_joints_deg=s.target_joints,
                )
                s.roundtrip_joint_err_deg = _roundtrip_err_deg(
                    s.target_joints, ik_after.joints_deg
                )
                pos_shift = math.dist(fk_before.xyz_mm, fk_after.xyz_mm)
                rot_shift = rotation_angle_deg(fk_before.rotation, fk_after.rotation)
                detail = "，".join(parts)
                if not s.limit_warnings:  # 状态：原本未超限但随连续段同步解绕
                    detail += "，随连续段同步解绕"
                detail += f"，空间位姿 {pos_shift:.3f} mm / {rot_shift:.3f}° 无损"
                s.repair_level = "L1_TURN"
                s.repair_detail = detail
                s.repair_pos_shift_mm = float(pos_shift)
                s.repair_rot_shift_deg = float(rot_shift)
                s.limit_warnings = list(check_joint_limits(s.target_joints, target_model))
                if s.target_is_cartesian:
                    s.xyz_mm = fk_after.xyz_mm
                    s.wpr_deg = fk_after.wpr_deg
                    s.target_config = fk_after.config.format()
                    if s.src_cfg is not None:
                        s.config_changed = fk_after.config != s.src_cfg

            for s in candidates:  # 状态：逐点 L1 导轨补偿与 L2 微调
                if not check_joint_limits(s.target_joints, target_model):
                    continue
                result = repair_pose_limits(
                    s.target_joints,
                    target_model,
                    rail_mm=s.rail_mm,
                    rail_limits_mm=options.rail_limits_mm,
                    rail_axis_sign=options.rail_axis_sign,
                    uframe_xyzwpr=options.uframe_xyzwpr,
                    utool_xyzwpr=options.utool_xyzwpr,
                    reference_wpr=s.ref_wpr,
                )
                s.target_joints = result.joints_deg
                s.rail_mm = result.rail_mm
                s.rail_delta_mm = float(result.rail_delta_mm)
                s.repair_pos_shift_mm += float(result.pos_shift_mm)
                s.repair_rot_shift_deg += float(result.rot_shift_deg)
                if s.repair_detail is None:
                    s.repair_detail = result.detail
                else:
                    s.repair_detail = f"{s.repair_detail}；{result.detail}"
                if (
                    s.repair_level is None
                    or _REPAIR_LEVEL_RANK.get(result.level, 0)
                    > _REPAIR_LEVEL_RANK.get(s.repair_level, 0)
                ):
                    s.repair_level = result.level
                if s.target_is_cartesian:
                    s.xyz_mm = result.xyz_mm
                    s.wpr_deg = result.wpr_deg
                    s.target_config = result.config.format()
                    if s.src_cfg is not None:
                        s.config_changed = result.config != s.src_cfg
                fk_new = forward_kinematics(
                    s.target_joints,
                    target_model,
                    uframe_xyzwpr=options.uframe_xyzwpr,
                    utool_xyzwpr=options.utool_xyzwpr,
                    reference_wpr=s.ref_wpr,
                )
                ik_new = inverse_kinematics(
                    fk_new.xyz_mm,
                    fk_new.wpr_deg,
                    fk_new.config,
                    target_model,
                    uframe_xyzwpr=options.uframe_xyzwpr,
                    utool_xyzwpr=options.utool_xyzwpr,
                    prev_joints_deg=s.target_joints,
                )
                s.roundtrip_joint_err_deg = _roundtrip_err_deg(
                    s.target_joints, ik_new.joints_deg
                )
                s.limit_warnings = list(check_joint_limits(s.target_joints, target_model))

            for s in candidates:  # 状态：按最终修复等级统计点数
                if s.repair_level in ("L1_TURN", "L1_RAIL"):
                    repaired_l1_count += 1
                elif s.repair_level in ("L2_POSE", "L2_CLAMP"):
                    repaired_l2_count += 1

    # ------- 腕部 + 710 mm 扫描球风险评定 -------
    candidate_pos_by_idx = {s.idx: i for i, s in enumerate(candidates)}
    for s in states:
        if (
            s.target_joints is None
            or len(s.target_joints) != 6
            or s.initial_target_joints is None
        ):
            continue
        wrist_shift, scanner_shift, radial_out, dz_val = estimate_scanner_shift_mm(
            s.initial_target_joints,
            s.target_joints,
            target_model,
            rail_delta_mm=s.rail_delta_mm,
            rail_axis_sign=options.rail_axis_sign,
            uframe_xyzwpr=options.uframe_xyzwpr,
            utool_xyzwpr=options.utool_xyzwpr,
        )
        s.wrist_shift_mm = float(wrist_shift)
        s.scanner_shift_est_mm = float(scanner_shift)
        s.radial_out_mm = float(radial_out)
        s.dz_mm = float(dz_val)
        s.shift_direction = _describe_shift_direction(
            s.wrist_shift_mm, s.scanner_shift_est_mm, radial_out, dz_val
        )
        level = s.repair_level
        if level == "L1_TURN":
            pos_idx = candidate_pos_by_idx.get(s.idx)
            boundary = True
            if pos_idx is not None:
                has_prev = pos_idx > 0
                has_next = pos_idx + 1 < len(candidates)
                if has_prev or has_next:  # 状态：比较相邻点切圈差异判首尾边界
                    prev_shift = candidates[pos_idx - 1].turn_shifts if has_prev else None
                    next_shift = candidates[pos_idx + 1].turn_shifts if has_next else None
                    boundary = (
                        (prev_shift is not None and prev_shift != s.turn_shifts)
                        or (next_shift is not None and next_shift != s.turn_shifts)
                    )
            _merge_risk(s, "MEDIUM" if boundary else "LOW")
        elif level == "L1_RAIL":
            _merge_risk(s, "LOW")
        elif level == "L2_POSE":
            if scanner_shift > 25.0 or radial_out > 1.0:
                _merge_risk(s, "HIGH")
            elif scanner_shift > 10.0:
                _merge_risk(s, "MEDIUM")
            else:
                _merge_risk(s, "LOW")
        elif level == "L2_CLAMP":
            _merge_risk(s, "HIGH")
        if s.limit_warnings:  # 状态：关闭自动修复或修复后仍有残留告警判高风险
            _merge_risk(s, "HIGH")

    # ------- L 段中段腕部奇异点检测与 WJNT 自动补丁 -------
    wjnt_patch_items: list[tuple[tuple[int, int], str]] = []
    wjnt_patched_spans: set[tuple[int, int]] = set()
    wjnt_patched_count = 0
    state_by_idx = {s.idx: s for s in states}
    prev_state: _PointState | None = None
    for line in program.motion_lines:
        curr_state = state_by_idx.get(line.point_index)
        if (
            prev_state is not None
            and curr_state is not None
            and prev_state.initial_target_joints is not None
            and curr_state.initial_target_joints is not None
            and prev_state.target_joints is not None
            and curr_state.target_joints is not None
            and (prev_state.turn_shifts or curr_state.turn_shifts)
        ):  # 状态：切圈解绕后复查是否把转角放大成大跨度转腕
            prev_init = prev_state.initial_target_joints
            curr_init = curr_state.initial_target_joints
            prev_now = prev_state.target_joints
            curr_now = curr_state.target_joints
            for axis in (3, 5):
                d_orig = abs(float(curr_init[axis]) - float(prev_init[axis]))
                d_new = abs(float(curr_now[axis]) - float(prev_now[axis]))
                if d_new > 180.0 and d_new - d_orig > 180.0:
                    _merge_risk(curr_state, "HIGH")
                    curr_state.risk_warnings.append(
                        f"P[{curr_state.idx}] [L1切圈大跨度转腕] 第 {line.line_no} 行 "
                        f"{line.cmd} P[{prev_state.idx}]->P[{curr_state.idx}] "
                        f"J{axis + 1} 转角由 {d_orig:.1f}° 放大至 {d_new:.1f}°，"
                        f"请 T1 低速确认扫描球间隙（高风险）"
                    )
        if (
            line.cmd == "L"
            and prev_state is not None
            and curr_state is not None
            and prev_state.status == "converted"
            and curr_state.status == "converted"
            and prev_state.target_joints is not None
            and curr_state.target_joints is not None
            and len(prev_state.target_joints) == 6
            and len(curr_state.target_joints) == 6
            and tuple(prev_state.target_joints) != tuple(curr_state.target_joints)
        ):
            try:
                sig = analyze_linear_segment_singularity(
                    prev_state.target_joints,
                    curr_state.target_joints,
                    target_model,
                    uframe_xyzwpr=options.uframe_xyzwpr,
                    utool_xyzwpr=options.utool_xyzwpr,
                )
            except KinematicsError:  # 状态：奇异点分析异常时跳过该段
                sig = None
            if sig is not None:
                if (
                    curr_state.min_linear_j5_deg is None
                    or sig.min_abs_j5_deg < curr_state.min_linear_j5_deg
                ):
                    curr_state.min_linear_j5_deg = float(sig.min_abs_j5_deg)
                reason = sig.needs_wjnt_reason
                if reason is not None:
                    rs_min = (
                        sig.rs_world_min_j5_deg
                        if sig.rs_world_min_j5_deg is not None
                        else sig.min_abs_j5_deg
                    )
                    sl_min = (
                        sig.slerp_min_j5_deg
                        if sig.slerp_min_j5_deg is not None
                        else sig.min_abs_j5_deg
                    )
                    err_j4, err_j6 = sig.turn_mismatch_deg
                    if options.auto_repair_limits and not line.has_wjnt:
                        patch = patch_motion_line_wjnt(text, line)
                        if patch is not None:
                            if patch[0] not in wjnt_patched_spans:
                                wjnt_patched_spans.add(patch[0])
                                wjnt_patch_items.append(patch)
                                wjnt_patched_count += 1
                            curr_state.wjnt_patched = True
                        if reason == "SINGULARITY":
                            seg_level = (
                                "HIGH" if sig.wjnt_scanner_dev_mm > 25.0
                                else "MEDIUM" if sig.wjnt_scanner_dev_mm > 10.0
                                else "LOW"
                            )
                            _merge_risk(curr_state, seg_level)
                            curr_state.risk_warnings.append(
                                f"P[{curr_state.idx}] [L段奇异点-已自动补WJNT] 第 {line.line_no} 行 "
                                f"L P[{prev_state.idx}]->P[{curr_state.idx}] "
                                f"RS WORLD 中段最小|J5|={rs_min:.2f}°、"
                                f"SLERP 中段最小|J5|={sl_min:.2f}°(<4°)，已自动追加 WJNT 避免 SRVO-114；"
                                f"端点 0 偏移，过渡途中扫描球侧摆约 {sig.wjnt_scanner_dev_mm:.1f} mm"
                                f"（{RISK_LEVEL_LABELS[seg_level]}）"
                            )
                        elif reason == "TURN_REVERSAL":
                            _merge_risk(curr_state, "HIGH")
                            curr_state.risk_warnings.append(
                                f"P[{curr_state.idx}] [L段反向绕圈-已自动补WJNT] 第 {line.line_no} 行 "
                                f"L P[{prev_state.idx}]->P[{curr_state.idx}] J4 圈数偏差 "
                                f"{err_j4:+.1f}°、J6 圈数偏差 {err_j6:+.1f}°"
                                f"（避免最短角插补反方向绕圈差 360°，已自动追加 WJNT，请 T1 低速确认）"
                            )
                        else:  # 状态：MID_LIMIT 中段越限补 WJNT
                            seg_level = (
                                "HIGH" if sig.wjnt_scanner_dev_mm > 25.0
                                else "MEDIUM" if sig.wjnt_scanner_dev_mm > 10.0
                                else "LOW"
                            )
                            _merge_risk(curr_state, seg_level)
                            axes_text = "/".join(sig.mid_limit_axes)
                            curr_state.risk_warnings.append(
                                f"P[{curr_state.idx}] [L段中段超限-已自动补WJNT] 第 {line.line_no} 行 "
                                f"L P[{prev_state.idx}]->P[{curr_state.idx}] 中段越限轴 "
                                f"{axes_text}，WJNT 已消除中段 MOTN-017 超限；"
                                f"过渡途中扫描球侧摆约 {sig.wjnt_scanner_dev_mm:.1f} mm"
                                f"（{RISK_LEVEL_LABELS[seg_level]}）"
                            )
                    elif not options.auto_repair_limits and not line.has_wjnt:
                        _merge_risk(curr_state, "HIGH")
                        if reason == "SINGULARITY":
                            curr_state.risk_warnings.append(
                                f"P[{curr_state.idx}] [L段奇异点预警] 第 {line.line_no} 行 "
                                f"L P[{prev_state.idx}]->P[{curr_state.idx}] "
                                f"RS WORLD 最小|J5|={rs_min:.2f}°、SLERP 最小|J5|={sl_min:.2f}°"
                                f"(<4°)，运行可能报 SRVO-114，建议补 WJNT 或改 J"
                            )
                        elif reason == "TURN_REVERSAL":
                            curr_state.risk_warnings.append(
                                f"P[{curr_state.idx}] [L段反向绕圈预警] 第 {line.line_no} 行 "
                                f"L P[{prev_state.idx}]->P[{curr_state.idx}] J4 圈数偏差 "
                                f"{err_j4:+.1f}°、J6 圈数偏差 {err_j6:+.1f}°"
                                f"（最短角插补反方向绕圈差 360°，建议补 WJNT 或改 J）"
                            )
                        else:
                            axes_text = "/".join(sig.mid_limit_axes)
                            curr_state.risk_warnings.append(
                                f"P[{curr_state.idx}] [L段中段超限预警] 第 {line.line_no} 行 "
                                f"L P[{prev_state.idx}]->P[{curr_state.idx}] 中段越限轴 "
                                f"{axes_text}，运行可能报 MOTN-017，建议补 WJNT 或改 J"
                            )
                elif sig.mid_limit_axes and sig.wjnt_mid_limit_axes and not line.has_wjnt:
                    _merge_risk(curr_state, "HIGH")
                    curr_state.risk_warnings.append(
                        f"P[{curr_state.idx}] [L段中段超限预警] 第 {line.line_no} 行 "
                        f"L P[{prev_state.idx}]->P[{curr_state.idx}] 中段越限轴 "
                        f"{'/'.join(sig.mid_limit_axes)}，补 WJNT 仍无法消除中段越限"
                        f"（残留 {'/'.join(sig.wjnt_mid_limit_axes)}），需人工改 J 或增补过渡点"
                    )
                elif sig.min_abs_j5_deg < 5.0 and not line.has_wjnt:
                    _merge_risk(curr_state, "MEDIUM")
                    curr_state.risk_warnings.append(
                        f"P[{curr_state.idx}] [L段近奇异提醒] 第 {line.line_no} 行 "
                        f"L P[{prev_state.idx}]->P[{curr_state.idx}] 中段最小|J5|="
                        f"{sig.min_abs_j5_deg:.2f}°(<5°)，建议 T1 低速确认"
                    )
        prev_state = curr_state

    # ------- 阶段三：生成两版替换文本 -------
    joint_replacements: list[tuple[tuple[int, int], str]] = []
    target_replacements: list[tuple[tuple[int, int], str]] = []
    for s in states:
        if not s.rewrite_joint and not s.rewrite_target:
            continue
        gp1 = s.gp1
        if gp1 is None or s.target_joints is None:
            continue
        uf = s.uf if s.uf is not None else 0
        ut = s.ut if s.ut is not None else 0
        ext_mm = s.ext_axis_mm
        if (
            s.rail_source == "gp1_e1"
            and abs(s.rail_delta_mm) > 1e-6
            and s.rail_mm is not None
        ):  # 状态：E1 导轨已被补偿时同步改写
            ext_mm = s.rail_mm
        if s.rewrite_joint:  # 状态：关节版按目标关节角改写
            joint_text = format_gp1_joint(
                uf,
                ut,
                s.target_joints,
                newline=nl,
                ext_axis_mm=ext_mm,
                ext_axis_label=s.ext_axis_label,
            )
            joint_replacements.append((gp1.span, joint_text))
        if s.rewrite_target:  # 状态：目标版按需写笛卡尔或关节
            if s.target_is_cartesian:
                target_text = format_gp1_cartesian(
                    uf,
                    ut,
                    s.xyz_mm,
                    s.wpr_deg,
                    s.target_config or "",
                    newline=nl,
                    ext_axis_mm=ext_mm,
                )
            else:
                target_text = format_gp1_joint(
                    uf,
                    ut,
                    s.target_joints,
                    newline=nl,
                    ext_axis_mm=ext_mm,
                    ext_axis_label=s.ext_axis_label,
                )
            target_replacements.append((gp1.span, target_text))
        if (
            s.rail_source == "gp3"
            and s.gp3 is not None
            and s.rail_mm is not None
            and abs(s.rail_delta_mm) > 1e-6
        ):  # 状态：仅实际调整导轨时改写 GP3 数值区间
            width = max(10, s.gp3.value_span[1] - s.gp3.value_span[0])
            gp3_text = fanuc_num(s.rail_mm, width=width)
            joint_replacements.append((s.gp3.value_span, gp3_text))
            target_replacements.append((s.gp3.value_span, gp3_text))
    for patch_item in wjnt_patch_items:  # 状态：WJNT 补丁同时写入两版并去重
        if patch_item[0] not in {span for span, _ in joint_replacements}:
            joint_replacements.append(patch_item)
        if patch_item[0] not in {span for span, _ in target_replacements}:
            target_replacements.append(patch_item)

    # ------- 阶段四：汇总报告与告警 -------
    reports: list[PointReport] = []
    all_warnings: list[str] = []
    all_errors: list[str] = []
    converted_count = 0
    kept_count = 0
    failed_count = 0
    risk_high_count = 0
    risk_medium_count = 0
    risk_low_count = 0
    high_risk_points: set[int] = set()
    for s in states:
        point_warnings = s.base_warnings + s.limit_warnings + s.risk_warnings
        if s.repair_level is not None and s.repair_detail is not None:
            tag = _REPAIR_TAG.get(s.repair_level, "[L1 自动调整]")
            risk_cn = RISK_LEVEL_LABELS.get(s.risk_level, "无")
            direction = s.shift_direction or "腕部与扫描球 0 偏移"
            point_warnings = point_warnings + [
                f"P[{s.idx}] {tag} {s.repair_detail}，腕部偏移 {s.wrist_shift_mm:.1f} mm，"
                f"{direction}，扫描球估算偏移 {s.scanner_shift_est_mm:.1f} mm（{risk_cn}）"
            ]
        all_warnings.extend(point_warnings)
        all_errors.extend(s.errors)
        if s.status == "converted":
            converted_count += 1
        elif s.status == "failed":
            failed_count += 1
        else:
            kept_count += 1
        if s.risk_level == "HIGH":
            risk_high_count += 1
            high_risk_points.add(s.idx)
        elif s.risk_level == "MEDIUM":
            risk_medium_count += 1
        elif s.risk_level == "LOW":
            risk_low_count += 1
        reports.append(
            PointReport(
                index=s.idx,
                kind=s.kind,
                comment=s.point.comment,
                status=s.status,
                motions=s.motions,
                uf=s.uf,
                ut=s.ut,
                source_config=s.source_config,
                target_config=s.target_config,
                config_changed=s.config_changed,
                singular=s.singular,
                ik_pos_err_mm=s.ik_pos_err_mm,
                ik_rot_err_deg=s.ik_rot_err_deg,
                roundtrip_joint_err_deg=s.roundtrip_joint_err_deg,
                joints_deg=s.target_joints,
                target_xyz_mm=s.xyz_mm,
                target_wpr_deg=s.wpr_deg,
                source_joints_deg=s.source_joints,
                warnings=tuple(point_warnings),
                errors=tuple(s.errors),
                repair_level=s.repair_level,
                repair_detail=s.repair_detail,
                repair_pos_shift_mm=s.repair_pos_shift_mm,
                repair_rot_shift_deg=s.repair_rot_shift_deg,
                rail_mm=s.rail_mm,
                rail_delta_mm=s.rail_delta_mm,
                risk_level=s.risk_level,
                wrist_shift_mm=s.wrist_shift_mm,
                scanner_shift_est_mm=s.scanner_shift_est_mm,
                shift_direction=s.shift_direction,
                wjnt_patched=s.wjnt_patched,
                min_linear_j5_deg=s.min_linear_j5_deg,
            )
        )

    joint_ls_text = apply_replacements(
        text, joint_replacements,
        sync_filename=options.sync_filename, prog_name=program.prog_name,
    )
    target_ls_text = apply_replacements(
        text, target_replacements,
        sync_filename=options.sync_filename, prog_name=program.prog_name,
    )

    pos_values = [r.ik_pos_err_mm for r in reports if r.ik_pos_err_mm is not None]
    rot_values = [r.ik_rot_err_deg for r in reports if r.ik_rot_err_deg is not None]
    rt_values = [r.roundtrip_joint_err_deg for r in reports if r.roundtrip_joint_err_deg is not None]

    return FileConversionResult(
        source_label=source_label,
        prog_name=program.prog_name,
        encoding=encoding,
        newline=nl,
        point_count=len(reports),
        converted_count=converted_count,
        kept_count=kept_count,
        failed_count=failed_count,
        max_ik_pos_err_mm=max(pos_values, default=0.0),
        max_ik_rot_err_deg=max(rot_values, default=0.0),
        max_roundtrip_joint_err_deg=max(rt_values, default=0.0),
        warnings=tuple(all_warnings),
        errors=tuple(all_errors),
        points=tuple(reports),
        joint_ls_text=joint_ls_text,
        target_ls_text=target_ls_text,
        preserve_pulses=options.preserve_pulses,
        repaired_l1_count=repaired_l1_count,
        repaired_l2_count=repaired_l2_count,
        auto_repair_limits=options.auto_repair_limits,
        risk_high_count=risk_high_count,
        risk_medium_count=risk_medium_count,
        risk_low_count=risk_low_count,
        high_risk_points=tuple(sorted(high_risk_points)),
        wjnt_patched_count=wjnt_patched_count,
    )


# ------- 报告写出 -------


def _tp_status_text(rec: FileConversionRecord) -> str:
    """生成 CSV 中的 TP 编译状态文本。"""
    if rec.tp_error is not None:  # 状态：优先展示编译失败原因
        return f"失败: {rec.tp_error}"
    if rec.tp_out is not None:  # 状态：成功时按告警条数补后缀
        if rec.tp_warnings:
            return f"已编译 ({len(rec.tp_warnings)}条告警)"
        return "已编译"
    return ""


def _compile_result_tp(
    result: FileConversionResult,
    tp_target: Path,
    profile: RgxProfile,
    *,
    prefer_target: bool,
    strict: bool,
) -> tuple[str | None, tuple[str, ...], str | None]:
    """为一个已转换结果编译 TP，返回输出路径、告警与错误。"""
    if result.failed_count > 0 or result.errors:  # 状态：存在失败点位时跳过 TP 编译
        return None, (), "存在转换失败点位，已跳过 TP 编译"
    ls_source = result.target_ls_text if prefer_target else result.joint_ls_text
    try:
        tp_bytes, comp_report = compile_ls_to_tp(ls_source, profile, strict=strict)
        tp_target.parent.mkdir(parents=True, exist_ok=True)
        tp_target.write_bytes(tp_bytes)
    except CompileError as exc:  # 状态：编译错误只记录在当前文件
        return None, (), str(exc)
    except Exception as exc:  # 状态：写出等其它异常同样不中断整批
        return None, (), str(exc)
    return str(tp_target), tuple(comp_report.warnings), None


def _write_reports(out_root: Path, report: BatchConversionReport, json_path: Path, csv_path: Path) -> None:
    """写出 JSON 与 UTF-8-SIG 编码的 CSV 报告。"""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "源文件", "相对路径", "程序名", "编码", "点数", "已转换", "保留", "失败",
        "最大IK位置误差(mm)", "最大IK姿态误差(deg)", "最大回代关节误差(deg)",
        "告警数", "错误数", "错误摘要", "关节版输出", "笛卡尔版输出",
        "L1无损修复", "L2微调",
        "WJNT补丁数", "高风险点数", "中风险点数", "低风险点数", "高风险点号清单",
        "TP输出", "TP编译状态",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for rec in report.files:
            res = rec.result
            writer.writerow([
                rec.source_path,
                rec.relative_path,
                res.prog_name,
                res.encoding,
                res.point_count,
                res.converted_count,
                res.kept_count,
                res.failed_count,
                f"{res.max_ik_pos_err_mm:.6f}",
                f"{res.max_ik_rot_err_deg:.6f}",
                f"{res.max_roundtrip_joint_err_deg:.6f}",
                len(res.warnings),
                len(res.errors),
                " | ".join(res.errors),
                rec.joint_out or "",
                rec.target_out or "",
                res.repaired_l1_count,
                res.repaired_l2_count,
                res.wjnt_patched_count,
                res.risk_high_count,
                res.risk_medium_count,
                res.risk_low_count,
                ", ".join(f"P[{i}]" for i in res.high_risk_points),
                rec.tp_out or "",
                _tp_status_text(rec),
            ])


# ------- 单文件与目录入口 -------


def convert_path(
    input_path: Path,
    output_dir: Path | None = None,
    options: ConvertOptions = ConvertOptions(),
    *,
    emit_joint: bool = True,
    emit_target: bool = True,
    joint_out: Path | None = None,
    target_out: Path | None = None,
    recursive: bool = False,
    write_report: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
    emit_tp: bool = False,
    tp_out: Path | None = None,
    rgx_path: Path | None = None,
    tp_strict: bool = False,
) -> BatchConversionReport:
    """转换单个 .LS 文件或目录下的全部 .ls 程序。"""
    src = Path(input_path)
    if not src.exists():  # 状态：输入不存在直接报错
        raise FileNotFoundError(f"输入路径不存在: {src}")

    target_dir_name = options.target_model.strip().lower()
    if output_dir is None:  # 状态：未指定输出目录时按输入位置派生
        if src.is_dir():
            out_root = src.parent / f"{src.name}_converted"
        else:
            out_root = src.parent / "converted"
    else:
        out_root = Path(output_dir)

    records: list[FileConversionRecord] = []
    skipped: list[str] = []
    prefer_target_source = emit_target or not emit_joint  # 状态：仅 emit_joint 时改用关节版编译
    rgx_profile: RgxProfile | None = None
    if emit_tp:  # 状态：批处理前统一解析一次站点配置
        rgx_profile = (
            load_rgx_profile(rgx_path) if rgx_path is not None else default_site_profile()
        )

    if src.is_dir():
        # 状态：目录模式不接受单文件输出路径
        if joint_out is not None or target_out is not None or tp_out is not None:
            raise ValueError("目录输入模式不支持 --joint-out / --cart-out / --tp-out")
        out_root.mkdir(parents=True, exist_ok=True)  # 状态：目录模式必须写出到 out_root
        out_resolved = out_root.resolve()
        candidates = list(src.rglob("*") if recursive else src.iterdir())
        ls_files = [
            p for p in candidates
            if p.is_file() and p.suffix.lower() == ".ls" and out_resolved not in p.resolve().parents
        ]
        ls_files.sort(key=lambda p: p.relative_to(src).as_posix().lower())
        total = len(ls_files)
        done = 0
        for path in ls_files:
            rel = path.relative_to(src)
            text, enc = read_ls_file(path)
            if not is_tp_ls_text(text):  # 状态：跳过系统日志等非 TP 文件
                skipped.append(rel.as_posix())
                done += 1  # 状态：跳过日志同样计入进度
                if progress_callback is not None:
                    progress_callback(done, total, rel.as_posix())
                continue
            result = convert_ls_text(text, options, encoding=enc, source_label=str(path))
            joint_target = out_root / "joint" / rel
            cart_target = out_root / target_dir_name / rel
            if emit_joint:
                write_ls_file(joint_target, result.joint_ls_text, encoding=result.encoding)
            if emit_target:
                write_ls_file(cart_target, result.target_ls_text, encoding=result.encoding)
            tp_path_str: str | None = None
            tp_warnings: tuple[str, ...] = ()
            tp_error: str | None = None
            if emit_tp and rgx_profile is not None:  # 状态：目录模式 .TP 写到 tp 子目录
                tp_path_str, tp_warnings, tp_error = _compile_result_tp(
                    result,
                    out_root / "tp" / rel.with_suffix(".tp"),
                    rgx_profile,
                    prefer_target=prefer_target_source,
                    strict=tp_strict,
                )
            records.append(
                FileConversionRecord(
                    source_path=str(path),
                    relative_path=rel.as_posix(),
                    result=result,
                    joint_out=str(joint_target) if emit_joint else None,
                    target_out=str(cart_target) if emit_target else None,
                    tp_out=tp_path_str,
                    tp_warnings=tp_warnings,
                    tp_error=tp_error,
                )
            )
            done += 1
            if progress_callback is not None:
                progress_callback(done, total, rel.as_posix())
    else:
        text, enc = read_ls_file(src)
        if not is_tp_ls_text(text):  # 状态：单文件非 TP 程序直接报错
            raise ValueError(f"输入文件不是 TP 程序: {src}")
        result = convert_ls_text(text, options, encoding=enc, source_label=str(src))
        joint_target = Path(joint_out) if joint_out is not None else out_root / "joint" / src.name
        cart_target = Path(target_out) if target_out is not None else out_root / target_dir_name / src.name
        tp_target = (
            Path(tp_out)
            if tp_out is not None
            else out_root / "tp" / src.with_suffix(".tp").name
        )
        out_root_resolved = out_root.resolve()
        writes_under_out_root = (
            (emit_joint and joint_target.resolve().is_relative_to(out_root_resolved))
            or (emit_target and cart_target.resolve().is_relative_to(out_root_resolved))
            or (emit_tp and tp_target.resolve().is_relative_to(out_root_resolved))
        )
        if writes_under_out_root or write_report:  # 状态：仅确有输出落在 out_root 时才建目录
            out_root.mkdir(parents=True, exist_ok=True)
        if emit_joint:
            write_ls_file(joint_target, result.joint_ls_text, encoding=result.encoding)
        if emit_target:
            write_ls_file(cart_target, result.target_ls_text, encoding=result.encoding)
        tp_path_str = None
        tp_warnings = ()
        tp_error = None
        if emit_tp and rgx_profile is not None:  # 状态：单文件模式按 tp_out 或默认 tp 子目录写出
            tp_path_str, tp_warnings, tp_error = _compile_result_tp(
                result,
                tp_target,
                rgx_profile,
                prefer_target=prefer_target_source,
                strict=tp_strict,
            )
        records.append(
            FileConversionRecord(
                source_path=str(src),
                relative_path=src.name,
                result=result,
                joint_out=str(joint_target) if emit_joint else None,
                target_out=str(cart_target) if emit_target else None,
                tp_out=tp_path_str,
                tp_warnings=tp_warnings,
                tp_error=tp_error,
            )
        )
        if progress_callback is not None:  # 状态：单文件模式完成即回调一次
            progress_callback(1, 1, src.name)

    json_path = out_root / "conversion_report.json"
    csv_path = out_root / "conversion_report.csv"
    report = BatchConversionReport(
        input_path=str(src),
        output_dir=str(out_root),
        target_model=options.target_model,
        files=tuple(records),
        skipped_files=tuple(skipped),
        report_json=str(json_path) if write_report else None,
        report_csv=str(csv_path) if write_report else None,
        preserve_pulses=options.preserve_pulses,
        auto_repair_limits=options.auto_repair_limits,
        emit_tp=emit_tp,
        rgx_path=str(rgx_path) if rgx_path is not None else None,
    )
    if write_report:  # 状态：按需写出 JSON 与 CSV
        out_root.mkdir(parents=True, exist_ok=True)
        _write_reports(out_root, report, json_path, csv_path)
    return report
