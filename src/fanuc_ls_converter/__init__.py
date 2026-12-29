"""@File __init__.py
@Desc fanuc_ls_converter 包入口，导出解析、转换与运动学核心 API
@Note 命令行入口 main 指向 cli.main
"""

from __future__ import annotations

from . import cli
from .converter import (
    BatchConversionReport,
    ConvertOptions,
    FileConversionRecord,
    FileConversionResult,
    PointReport,
    compile_ls_text_to_tp,
    convert_ls_text,
    convert_path,
)
from .kinematics import (
    DEFAULT_SCANNER_OFFSET_MM,
    FanucConfig,
    IKResult,
    KinematicsError,
    LimitRepairResult,
    LinearSegmentSingularity,
    RobotModel,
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
    unwind_wrist_axis_sequence,
)
from .ls_io import (
    GP1Block,
    GP3Block,
    LSProgram,
    MotionLine,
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
from .validation_data import verify_benchmark

main = cli.main

__all__ = [
    "BatchConversionReport",
    "ConvertOptions",
    "FileConversionRecord",
    "FileConversionResult",
    "PointReport",
    "compile_ls_text_to_tp",
    "convert_ls_text",
    "convert_path",
    "DEFAULT_SCANNER_OFFSET_MM",
    "FanucConfig",
    "IKResult",
    "KinematicsError",
    "LimitRepairResult",
    "LinearSegmentSingularity",
    "RobotModel",
    "analyze_linear_segment_singularity",
    "check_joint_limits",
    "convert_cartesian_pose",
    "estimate_scanner_shift_mm",
    "forward_kinematics",
    "get_model",
    "inverse_kinematics",
    "j3_interlock_range",
    "pulse_transform_matrix",
    "remap_joints_preserve_pulses",
    "repair_pose_limits",
    "unwind_wrist_axis_sequence",
    "GP1Block",
    "GP3Block",
    "LSProgram",
    "MotionLine",
    "PointBlock",
    "apply_replacements",
    "fanuc_num",
    "format_gp1_cartesian",
    "format_gp1_joint",
    "is_tp_ls_text",
    "parse_ls",
    "patch_motion_line_wjnt",
    "read_ls_file",
    "write_ls_file",
    "verify_benchmark",
    "main",
]
