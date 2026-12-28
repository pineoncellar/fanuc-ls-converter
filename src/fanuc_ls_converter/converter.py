"""@File converter.py
@Desc 单文件与批量目录 FANUC .LS 跨机型转换引擎，输出关节版与目标机型笛卡尔版
@Note 按 /MN 运动顺序处理点位并维护前一关节角，转换结果附带 JSON 与 CSV 报告
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .kinematics import (
    RobotModel,
    convert_cartesian_pose,
    forward_kinematics,
    get_model,
    remap_joints_preserve_pulses,
)
from .ls_io import (
    PointBlock,
    apply_replacements,
    format_gp1_cartesian,
    format_gp1_joint,
    is_tp_ls_text,
    parse_ls,
    read_ls_file,
    write_ls_file,
)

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

    def to_dict(self) -> dict[str, object]:
        """转为报告字典，不包含完整文本正文。"""
        return {
            "source_label": self.source_label,
            "preserve_pulses": self.preserve_pulses,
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

    def to_dict(self) -> dict[str, object]:
        """转为报告字典。"""
        data: dict[str, object] = {
            "source_path": self.source_path,
            "relative_path": self.relative_path,
            "joint_out": self.joint_out,
            "target_out": self.target_out,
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
    def total_errors(self) -> int:
        """错误条数。"""
        return sum(len(rec.result.errors) for rec in self.files)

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


def _limit_warnings_for(joints: tuple[float, ...], model: RobotModel) -> tuple[str, ...]:
    """按目标机型限位生成与运动学一致的软限位告警。"""
    out: list[str] = []
    for idx, (lo, hi) in enumerate(model.limits_deg):
        val = float(joints[idx])
        if val < lo - 1e-6 or val > hi + 1e-6:  # 状态：越限即告警
            over = val - hi if val > hi else lo - val
            out.append(
                f"{model.name} J{idx + 1}={val:.3f} 超出软限位 [{lo:.2f}, {hi:.2f}] (超限 {over:.3f}°)"
            )
    return tuple(out)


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

    joint_replacements: list[tuple[tuple[int, int], str]] = []
    target_replacements: list[tuple[tuple[int, int], str]] = []
    reports: list[PointReport] = []
    all_warnings: list[str] = []
    all_errors: list[str] = []

    prev_joints_deg: tuple[float, float, float, float, float, float] | None = None
    converted_count = 0
    kept_count = 0
    failed_count = 0

    for point in _ordered_points(program.points, program.mn_order):
        idx = point.index
        gp1 = point.gp1
        motions = program.point_motions.get(idx, ())
        point_warnings: list[str] = []
        point_errors: list[str] = []

        if gp1 is None:  # 状态：无 GP1 组整块原样保留
            msg = f"P[{idx}] 缺少 GP1 组，已原样保留"
            point_warnings.append(msg)
            all_warnings.append(msg)
            kept_count += 1
            reports.append(
                PointReport(
                    index=idx, kind="uninitialized", comment=point.comment, status="kept",
                    motions=motions, uf=None, ut=None, source_config=None, target_config=None,
                    config_changed=False, singular=False, ik_pos_err_mm=None, ik_rot_err_deg=None,
                    roundtrip_joint_err_deg=None, joints_deg=None, target_xyz_mm=None,
                    target_wpr_deg=None, warnings=tuple(point_warnings),
                )
            )
            continue

        if gp1.kind == "uninitialized":  # 状态：未初始化点位两版均保留并告警
            msg = f"P[{idx}] GP1 为未初始化状态，已原样保留"
            point_warnings.append(msg)
            all_warnings.append(msg)
            kept_count += 1
            reports.append(
                PointReport(
                    index=idx, kind=gp1.kind, comment=point.comment, status="kept", motions=motions,
                    uf=gp1.uf, ut=gp1.ut, source_config=gp1.config_str, target_config=None,
                    config_changed=False, singular=False, ik_pos_err_mm=None, ik_rot_err_deg=None,
                    roundtrip_joint_err_deg=None, joints_deg=gp1.joints_deg,
                    target_xyz_mm=None, target_wpr_deg=None, warnings=tuple(point_warnings),
                )
            )
            continue

        if gp1.kind == "joint":  # 状态：关节点更新前一关节角
            joints = gp1.joints_deg
            if joints is not None:
                prev_joints_deg = joints
            if joints is not None and _should_remap_joints(options, source_model, target_model):
                # 状态：保脉冲开启且跨机型，按减速比与轴耦合矩阵重映射原有关节点
                target_joints = remap_joints_preserve_pulses(joints, source_model, target_model)
                for limit_warning in _limit_warnings_for(target_joints, target_model):
                    text_warn = f"P[{idx}] {limit_warning}"
                    if text_warn not in point_warnings:  # 状态：同点告警去重
                        point_warnings.append(text_warn)
                        all_warnings.append(text_warn)
                uf = gp1.uf if gp1.uf is not None else 0
                ut = gp1.ut if gp1.ut is not None else 0
                joint_text = format_gp1_joint(
                    uf, ut, target_joints, newline=nl,
                    ext_axis_mm=gp1.ext_axis_mm, ext_axis_label=gp1.ext_axis_label or "J7",
                )
                joint_replacements.append((gp1.span, joint_text))
                if options.convert_existing_joint_in_target:  # 状态：目标版用重映射后关节角正解
                    try:
                        fk = forward_kinematics(
                            target_joints,
                            target_model,
                            uframe_xyzwpr=options.uframe_xyzwpr,
                            utool_xyzwpr=options.utool_xyzwpr,
                        )
                        target_text = format_gp1_cartesian(
                            uf, ut, fk.xyz_mm, fk.wpr_deg, fk.config.format(),
                            newline=nl, ext_axis_mm=gp1.ext_axis_mm,
                        )
                        target_replacements.append((gp1.span, target_text))
                        converted_count += 1
                        reports.append(
                            PointReport(
                                index=idx, kind=gp1.kind, comment=point.comment, status="converted",
                                motions=motions, uf=gp1.uf, ut=gp1.ut, source_config=None,
                                target_config=fk.config.format(), config_changed=False, singular=False,
                                ik_pos_err_mm=None, ik_rot_err_deg=None, roundtrip_joint_err_deg=None,
                                joints_deg=target_joints, source_joints_deg=joints,
                                target_xyz_mm=fk.xyz_mm, target_wpr_deg=fk.wpr_deg,
                                warnings=tuple(point_warnings),
                            )
                        )
                    except Exception as exc:  # 状态：关节点正解失败记错误
                        msg = f"P[{idx}] 关节点转笛卡尔失败: {exc}"
                        point_errors.append(msg)
                        all_errors.append(msg)
                        failed_count += 1
                        reports.append(
                            PointReport(
                                index=idx, kind=gp1.kind, comment=point.comment, status="failed",
                                motions=motions, uf=gp1.uf, ut=gp1.ut, source_config=None,
                                target_config=None, config_changed=False, singular=False,
                                ik_pos_err_mm=None, ik_rot_err_deg=None, roundtrip_joint_err_deg=None,
                                joints_deg=target_joints, source_joints_deg=joints,
                                target_xyz_mm=None, target_wpr_deg=None,
                                warnings=tuple(point_warnings), errors=tuple(point_errors),
                            )
                        )
                else:  # 状态：目标版同样改写为保脉冲关节角
                    target_replacements.append((gp1.span, joint_text))
                    converted_count += 1
                    reports.append(
                        PointReport(
                            index=idx, kind=gp1.kind, comment=point.comment, status="converted",
                            motions=motions, uf=gp1.uf, ut=gp1.ut, source_config=None,
                            target_config=None, config_changed=False, singular=False,
                            ik_pos_err_mm=None, ik_rot_err_deg=None, roundtrip_joint_err_deg=None,
                            joints_deg=target_joints, source_joints_deg=joints,
                            target_xyz_mm=None, target_wpr_deg=None,
                            warnings=tuple(point_warnings),
                        )
                    )
            elif options.convert_existing_joint_in_target and joints is not None:
                try:
                    fk = forward_kinematics(
                        joints,
                        target_model,
                        uframe_xyzwpr=options.uframe_xyzwpr,
                        utool_xyzwpr=options.utool_xyzwpr,
                    )
                    uf = gp1.uf if gp1.uf is not None else 0
                    ut = gp1.ut if gp1.ut is not None else 0
                    target_text = format_gp1_cartesian(
                        uf, ut, fk.xyz_mm, fk.wpr_deg, fk.config.format(),
                        newline=nl, ext_axis_mm=gp1.ext_axis_mm,
                    )
                    target_replacements.append((gp1.span, target_text))
                    converted_count += 1
                    reports.append(
                        PointReport(
                            index=idx, kind=gp1.kind, comment=point.comment, status="converted",
                            motions=motions, uf=gp1.uf, ut=gp1.ut, source_config=None,
                            target_config=fk.config.format(), config_changed=False, singular=False,
                            ik_pos_err_mm=None, ik_rot_err_deg=None, roundtrip_joint_err_deg=None,
                            joints_deg=joints, source_joints_deg=joints,
                            target_xyz_mm=fk.xyz_mm, target_wpr_deg=fk.wpr_deg,
                            warnings=tuple(point_warnings),
                        )
                    )
                except Exception as exc:  # 状态：关节点正解失败记错误
                    msg = f"P[{idx}] 关节点转笛卡尔失败: {exc}"
                    point_errors.append(msg)
                    all_errors.append(msg)
                    failed_count += 1
                    reports.append(
                        PointReport(
                            index=idx, kind=gp1.kind, comment=point.comment, status="failed",
                            motions=motions, uf=gp1.uf, ut=gp1.ut, source_config=None,
                            target_config=None, config_changed=False, singular=False,
                            ik_pos_err_mm=None, ik_rot_err_deg=None, roundtrip_joint_err_deg=None,
                            joints_deg=joints, source_joints_deg=joints,
                            target_xyz_mm=None, target_wpr_deg=None,
                            warnings=tuple(point_warnings), errors=tuple(point_errors),
                        )
                    )
            else:  # 状态：默认关节点两版均原样保留
                kept_count += 1
                reports.append(
                    PointReport(
                        index=idx, kind=gp1.kind, comment=point.comment, status="kept", motions=motions,
                        uf=gp1.uf, ut=gp1.ut, source_config=None, target_config=None,
                        config_changed=False, singular=False, ik_pos_err_mm=None, ik_rot_err_deg=None,
                        roundtrip_joint_err_deg=None, joints_deg=joints, source_joints_deg=joints,
                        target_xyz_mm=None, target_wpr_deg=None, warnings=tuple(point_warnings),
                    )
                )
            continue

        # 笛卡尔点位转换
        if gp1.uf not in (None, 0) and options.uframe_xyzwpr is None:  # 状态：非零用户系提醒
            msg = f"P[{idx}] 使用非零用户系 UF={gp1.uf}，未提供 --uframe 时按 UF0 处理"
            point_warnings.append(msg)
            all_warnings.append(msg)
        if "L" in motions or "C" in motions:  # 状态：关节版含 L/C 引用提醒
            cmd_text = "/".join(m for m in motions if m in ("L", "C"))
            msg = f"P[{idx}] 被 {cmd_text} 指令引用，关节版 LS 含该引用点，请确认目标控制器行为或优先使用 {options.target_model} 笛卡尔版"
            point_warnings.append(msg)
            all_warnings.append(msg)

        if gp1.xyz_mm is None or gp1.wpr_deg is None or gp1.config_str is None:
            msg = f"P[{idx}] 笛卡尔字段不完整，已原样保留"
            point_warnings.append(msg)
            all_warnings.append(msg)
            kept_count += 1
            reports.append(
                PointReport(
                    index=idx, kind=gp1.kind, comment=point.comment, status="kept", motions=motions,
                    uf=gp1.uf, ut=gp1.ut, source_config=gp1.config_str, target_config=None,
                    config_changed=False, singular=False, ik_pos_err_mm=None, ik_rot_err_deg=None,
                    roundtrip_joint_err_deg=None, joints_deg=None, target_xyz_mm=None,
                    target_wpr_deg=None, warnings=tuple(point_warnings),
                )
            )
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
            msg = f"P[{idx}] 位姿转换异常: {exc}"
            point_errors.append(msg)
            all_errors.append(msg)
            failed_count += 1
            reports.append(
                PointReport(
                    index=idx, kind=gp1.kind, comment=point.comment, status="failed", motions=motions,
                    uf=gp1.uf, ut=gp1.ut, source_config=gp1.config_str, target_config=None,
                    config_changed=False, singular=False, ik_pos_err_mm=None, ik_rot_err_deg=None,
                    roundtrip_joint_err_deg=None, joints_deg=None, target_xyz_mm=None,
                    target_wpr_deg=None, warnings=tuple(point_warnings), errors=tuple(point_errors),
                )
            )
            continue

        for limit_warning in converted.limit_warnings:
            text_warn = f"P[{idx}] {limit_warning}"
            if text_warn not in point_warnings:  # 状态：同点告警去重
                point_warnings.append(text_warn)
                all_warnings.append(text_warn)

        threshold_ok = (
            converted.ik_pos_err_mm <= options.max_ik_pos_err_mm
            and converted.ik_rot_err_deg <= options.max_ik_rot_err_deg
            and converted.roundtrip_joint_err_deg <= options.max_roundtrip_joint_err_deg
        )
        if not threshold_ok:  # 状态：任一误差超阈值视为该点失败
            msg = (
                f"P[{idx}] 误差超阈值: pos={converted.ik_pos_err_mm:.6f}mm, "
                f"rot={converted.ik_rot_err_deg:.6f}deg, "
                f"roundtrip={converted.roundtrip_joint_err_deg:.6f}deg"
            )
            point_errors.append(msg)
            all_errors.append(msg)
            failed_count += 1
            reports.append(
                PointReport(
                    index=idx, kind=gp1.kind, comment=point.comment, status="failed", motions=motions,
                    uf=gp1.uf, ut=gp1.ut, source_config=converted.source_config.format(),
                    target_config=converted.target_config.format(),
                    config_changed=converted.config_changed, singular=converted.singular,
                    ik_pos_err_mm=converted.ik_pos_err_mm, ik_rot_err_deg=converted.ik_rot_err_deg,
                    roundtrip_joint_err_deg=converted.roundtrip_joint_err_deg,
                    joints_deg=converted.joints_deg,
                    source_joints_deg=converted.source_joints_deg,
                    target_xyz_mm=converted.target_xyz_mm,
                    target_wpr_deg=converted.target_wpr_deg, warnings=tuple(point_warnings),
                    errors=tuple(point_errors),
                )
            )
            continue

        uf = gp1.uf if gp1.uf is not None else 0
        ut = gp1.ut if gp1.ut is not None else 0
        joint_text = format_gp1_joint(
            uf, ut, converted.joints_deg, newline=nl,
            ext_axis_mm=gp1.ext_axis_mm, ext_axis_label=gp1.ext_axis_label or "J7",
        )
        target_text = format_gp1_cartesian(
            uf, ut, converted.target_xyz_mm, converted.target_wpr_deg,
            converted.target_config.format(), newline=nl, ext_axis_mm=gp1.ext_axis_mm,
        )
        joint_replacements.append((gp1.span, joint_text))
        target_replacements.append((gp1.span, target_text))
        prev_joints_deg = converted.source_joints_deg
        converted_count += 1
        reports.append(
            PointReport(
                index=idx, kind=gp1.kind, comment=point.comment, status="converted", motions=motions,
                uf=gp1.uf, ut=gp1.ut, source_config=converted.source_config.format(),
                target_config=converted.target_config.format(),
                config_changed=converted.config_changed, singular=converted.singular,
                ik_pos_err_mm=converted.ik_pos_err_mm, ik_rot_err_deg=converted.ik_rot_err_deg,
                roundtrip_joint_err_deg=converted.roundtrip_joint_err_deg,
                joints_deg=converted.joints_deg,
                source_joints_deg=converted.source_joints_deg,
                target_xyz_mm=converted.target_xyz_mm,
                target_wpr_deg=converted.target_wpr_deg, warnings=tuple(point_warnings),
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
    )


# ------- 报告写出 -------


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

    if src.is_dir():
        if joint_out is not None or target_out is not None:  # 状态：目录模式不接受单文件输出路径
            raise ValueError("目录输入模式不支持 --joint-out / --cart-out")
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
            records.append(
                FileConversionRecord(
                    source_path=str(path),
                    relative_path=rel.as_posix(),
                    result=result,
                    joint_out=str(joint_target) if emit_joint else None,
                    target_out=str(cart_target) if emit_target else None,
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
        out_root_resolved = out_root.resolve()
        writes_under_out_root = (
            (emit_joint and joint_target.resolve().is_relative_to(out_root_resolved))
            or (emit_target and cart_target.resolve().is_relative_to(out_root_resolved))
        )
        if writes_under_out_root or write_report:  # 状态：仅确有输出落在 out_root 时才建目录
            out_root.mkdir(parents=True, exist_ok=True)
        if emit_joint:
            write_ls_file(joint_target, result.joint_ls_text, encoding=result.encoding)
        if emit_target:
            write_ls_file(cart_target, result.target_ls_text, encoding=result.encoding)
        records.append(
            FileConversionRecord(
                source_path=str(src),
                relative_path=src.name,
                result=result,
                joint_out=str(joint_target) if emit_joint else None,
                target_out=str(cart_target) if emit_target else None,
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
    )
    if write_report:  # 状态：按需写出 JSON 与 CSV
        out_root.mkdir(parents=True, exist_ok=True)
        _write_reports(out_root, report, json_path, csv_path)
    return report
