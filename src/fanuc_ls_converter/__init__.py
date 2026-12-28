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
    convert_ls_text,
    convert_path,
)
from .kinematics import (
    FanucConfig,
    IKResult,
    KinematicsError,
    RobotModel,
    convert_cartesian_pose,
    forward_kinematics,
    get_model,
    inverse_kinematics,
    pulse_transform_matrix,
    remap_joints_preserve_pulses,
)
from .ls_io import (
    GP1Block,
    LSProgram,
    PointBlock,
    apply_replacements,
    fanuc_num,
    format_gp1_cartesian,
    format_gp1_joint,
    is_tp_ls_text,
    parse_ls,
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
    "convert_ls_text",
    "convert_path",
    "FanucConfig",
    "IKResult",
    "KinematicsError",
    "RobotModel",
    "convert_cartesian_pose",
    "forward_kinematics",
    "get_model",
    "inverse_kinematics",
    "pulse_transform_matrix",
    "remap_joints_preserve_pulses",
    "GP1Block",
    "LSProgram",
    "PointBlock",
    "apply_replacements",
    "fanuc_num",
    "format_gp1_cartesian",
    "format_gp1_joint",
    "is_tp_ls_text",
    "parse_ls",
    "read_ls_file",
    "write_ls_file",
    "verify_benchmark",
    "main",
]
