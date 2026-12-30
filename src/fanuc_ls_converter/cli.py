"""@File cli.py
@Desc FANUC .LS 跨机型转换命令行入口，提供 convert 与 verify 两个子命令
@Note 点转换失败时返回退出码 1，全部成功返回 0
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from .converter import BatchConversionReport, ConvertOptions, convert_path
from .kinematics import DEFAULT_RAIL_LIMITS_MM
from .validation_data import verify_benchmark

# ------- 参数解析辅助 -------


def _parse_pose6(raw: str) -> tuple[float, float, float, float, float, float]:
    """解析 X,Y,Z,W,P,R 六元组参数。"""
    parts = [item for item in re.split(r"[,\s]+", raw.strip()) if item]
    if len(parts) != 6:  # 状态：分量数不为 6 直接报参数错误
        raise argparse.ArgumentTypeError(f"需要 6 个分量 X,Y,Z,W,P,R: {raw!r}")
    try:
        values = tuple(float(item) for item in parts)
    except ValueError as exc:  # 状态：非数字直接报参数错误
        raise argparse.ArgumentTypeError(f"位姿分量必须是数字: {raw!r}") from exc
    return (values[0], values[1], values[2], values[3], values[4], values[5])


def _parse_rail_limits(raw: str) -> tuple[float, float]:
    """解析外部导轨安全行程上下限参数。"""
    parts = [item for item in re.split(r"[,\s]+", raw.strip()) if item]
    if len(parts) != 2:  # 状态：分量数不为 2 直接报参数错误
        raise argparse.ArgumentTypeError(f"需要 2 个分量 下限,上限: {raw!r}")
    try:
        values = tuple(float(item) for item in parts)
    except ValueError as exc:  # 状态：非数字直接报参数错误
        raise argparse.ArgumentTypeError(f"导轨行程分量必须是数字: {raw!r}") from exc
    lo, hi = values[0], values[1]
    if not lo < hi:  # 状态：下限不小于上限时报参数错误
        raise argparse.ArgumentTypeError(f"导轨行程下限必须小于上限: {raw!r}")
    return (lo, hi)


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行解析器。"""
    parser = argparse.ArgumentParser(
        prog="fanuc-ls-converter",
        description="FANUC .LS 程序跨机型运动学转换工具",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    convert = subparsers.add_parser("convert", help="转换单个 .LS 文件或目录")
    convert.add_argument("input", type=Path, help="输入 .LS 文件或目录")
    convert.add_argument("-o", "--out", type=Path, default=None, help="输出根目录")
    convert.add_argument("--joint-out", type=Path, default=None, help="单文件模式关节版输出路径")
    convert.add_argument("--cart-out", type=Path, default=None, help="单文件模式目标笛卡尔版输出路径")
    convert.add_argument(
        "--only", choices=("both", "joint", "cart"), default="both",
        help="输出内容选择: both/joint/cart",
    )
    convert.add_argument("--source-model", default="210F", help="源机型名称")
    convert.add_argument("--target-model", default="125L", help="目标机型名称")
    convert.add_argument("--source-d4", type=float, default=None, help="覆盖源机型 d4 (mm)")
    convert.add_argument("--source-d6", type=float, default=None, help="覆盖源机型 d6 (mm)")
    convert.add_argument("--target-d4", type=float, default=None, help="覆盖目标机型 d4 (mm)")
    convert.add_argument("--target-d6", type=float, default=None, help="覆盖目标机型 d6 (mm)")
    convert.add_argument("--uframe", type=_parse_pose6, default=None, help="用户坐标系 X,Y,Z,W,P,R")
    convert.add_argument("--utool", type=_parse_pose6, default=None, help="工具坐标系 X,Y,Z,W,P,R")
    convert.add_argument(
        "--convert-existing-joint", action="store_true",
        help="目标版也将原有关节点转成笛卡尔点",
    )
    convert.add_argument(
        "--preserve-pulses",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "默认开启 210F->125L 保脉冲减速比+轴耦合换算，"
            "纯同关节角模式用 --no-preserve-pulses"
        ),
    )
    convert.add_argument("--sync-filename", action="store_true", help="同步 FILE_NAME 为程序名")
    convert.add_argument(
        "--auto-repair-limits",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="默认开启目标机型 L1/L2 超限自动修复，关闭用 --no-auto-repair-limits",
    )
    convert.add_argument(
        "--rail-sign",
        type=float,
        choices=(1.0, -1.0),
        default=1.0,
        help="外部导轨轴方向符号: 1.0 或 -1.0",
    )
    convert.add_argument(
        "--rail-limits",
        type=_parse_rail_limits,
        default=DEFAULT_RAIL_LIMITS_MM,
        help="外部导轨安全行程下限,上限 (mm)，默认 -50,3450",
    )
    convert.add_argument("-r", "--recursive", action="store_true", help="目录模式递归子目录")
    convert.add_argument("--no-report", action="store_true", help="不写出 JSON/CSV 报告")
    convert.add_argument(
        "--emit-tp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="转换后通过 fanuc-ls2tp 直接编译输出二进制 .TP 文件",
    )
    convert.add_argument(
        "--tp-out", type=Path, default=None, help="单文件模式 .TP 输出路径"
    )
    convert.add_argument(
        "--rgx",
        type=Path,
        default=None,
        help="可选 ROBOGUIDE .rgx 配置文件，缺省使用内置 125L+GP3 配置",
    )
    convert.add_argument(
        "--tp-strict",
        action="store_true",
        help="严格校验程序名长度与 GP3 限位，超限则中止该文件 TP 编译",
    )

    subparsers.add_parser("verify", help="运行基准点精度校验并打印结果")
    return parser


def _print_convert_summary(report: BatchConversionReport, only: str) -> None:
    """打印中文转换汇总信息。"""
    print("=== FANUC LS 转换汇总 ===")
    print(f"输入路径: {report.input_path}")
    print(f"输出目录: {report.output_dir}")
    print(f"保脉冲换算: {'开启' if report.preserve_pulses else '关闭'}")
    print(f"超限自动调整: {'开启' if report.auto_repair_limits else '关闭'}")
    print(
        f"自动调整点数: L1 无损 {report.total_repaired_l1}, L2 微调 {report.total_repaired_l2}"
    )
    print(f"WJNT 奇异点修复: {report.total_wjnt_patched} 行")
    print(
        f"风险分级点数: 高风险 {report.total_risk_high}, "
        f"中风险 {report.total_risk_medium}, 低风险 {report.total_risk_low}"
    )
    if report.total_risk_high > 0:  # 状态：列出各文件高风险点号清单
        print("高风险点号清单:")
        for rec in report.files:
            if rec.result.high_risk_points:
                pts = ", ".join(f"P[{i}]" for i in rec.result.high_risk_points)
                print(f"  [{rec.relative_path}] {pts}")
    print(f"处理文件数: {report.total_files}")
    print(f"跳过日志数: {len(report.skipped_files)}")
    print(f"转换点数: {report.total_points}")
    print(
        f"点位分布: 已转换 {report.total_converted}, 保留 {report.total_kept}, "
        f"失败 {report.total_failed}"
    )
    print(f"最大 IK 位置误差: {report.max_ik_pos_err_mm:.6f} mm")
    print(f"最大 IK 姿态误差: {report.max_ik_rot_err_deg:.6f} deg")
    print(f"最大回代关节误差: {report.max_roundtrip_joint_err_deg:.6f} deg")
    print(f"告警条数: {report.total_warnings}")
    print(f"错误条数: {report.total_errors}")
    print(f"输出选择: {only}")
    if report.emit_tp:  # 状态：开启 TP 编译时打印成功/失败统计与明细
        print(f"TP 编译: 成功 {report.total_tp_compiled} / 失败 {report.total_tp_failed}")
        for rec in report.files:
            if rec.tp_error is not None:
                print(f"  [{rec.relative_path}] TP 编译失败: {rec.tp_error}")
        for rec in report.files:
            for msg in rec.tp_warnings:
                print(f"  [{rec.relative_path}] TP 告警: {msg}")
    if report.report_json is not None:
        print(f"JSON 报告: {report.report_json}")
    if report.report_csv is not None:
        print(f"CSV 报告: {report.report_csv}")
    if report.total_warnings > 0:  # 状态：打印告警明细，最多 20 条
        all_warnings = [
            f"[{rec.relative_path}] {msg}"
            for rec in report.files
            for msg in rec.result.warnings
        ]
        print("告警明细:")
        for item in all_warnings[:20]:
            print(f"  {item}")
        if len(all_warnings) > 20:
            print(f"  ... 其余 {len(all_warnings) - 20} 条见报告")
    if report.skipped_files:  # 状态：列出跳过的非 TP 文件
        print("跳过文件:")
        for item in report.skipped_files:
            print(f"  {item}")
    if report.total_errors > 0:  # 状态：打印错误明细
        print("错误明细:")
        for rec in report.files:
            for msg in rec.result.errors:
                print(f"  [{rec.relative_path}] {msg}")


def _run_convert(args: argparse.Namespace) -> int:
    """执行 convert 子命令并返回退出码。"""
    emit_joint = args.only in ("both", "joint")
    emit_target = args.only in ("both", "cart")
    options = ConvertOptions(
        source_model=args.source_model,
        target_model=args.target_model,
        source_d4_mm=args.source_d4,
        source_d6_mm=args.source_d6,
        target_d4_mm=args.target_d4,
        target_d6_mm=args.target_d6,
        uframe_xyzwpr=args.uframe,
        utool_xyzwpr=args.utool,
        convert_existing_joint_in_target=args.convert_existing_joint,
        preserve_pulses=args.preserve_pulses,
        sync_filename=args.sync_filename,
        auto_repair_limits=args.auto_repair_limits,
        rail_axis_sign=args.rail_sign,
        rail_limits_mm=args.rail_limits,
    )
    try:
        report = convert_path(
            args.input,
            args.out,
            options,
            emit_joint=emit_joint,
            emit_target=emit_target,
            joint_out=args.joint_out,
            target_out=args.cart_out,
            recursive=args.recursive,
            write_report=not args.no_report,
            emit_tp=args.emit_tp,
            tp_out=args.tp_out,
            rgx_path=args.rgx,
            tp_strict=args.tp_strict,
        )
    except Exception as exc:  # 状态：运行异常转为退出码 1
        print(f"转换失败: {exc}", file=sys.stderr)
        return 1
    _print_convert_summary(report, args.only)
    if report.total_errors > 0 or report.total_failed > 0:  # 状态：存在点错误返回非零
        return 1
    if report.total_tp_failed > 0:  # 状态：存在 TP 编译失败返回非零
        return 1
    return 0


def _run_verify() -> int:
    """执行 verify 子命令并打印基准点校验结果。"""
    summary = verify_benchmark()
    print(summary.format_report())
    return 0


def _normalize_rail_limits_argv(argv: list[str]) -> list[str]:
    """将负号开头的 --rail-limits 取值合为等号形式，避免被 argparse 误判为选项。"""
    normalized: list[str] = []
    idx = 0
    while idx < len(argv):
        token = argv[idx]
        if (
            token == "--rail-limits"
            and idx + 1 < len(argv)
            and len(argv[idx + 1]) > 1
            and argv[idx + 1][0] == "-"
            and argv[idx + 1][1].isdigit()
        ):  # 状态：形如 -40,3425 的负端下限改用 --rail-limits= 形式
            normalized.append(f"--rail-limits={argv[idx + 1]}")
            idx += 2
            continue
        normalized.append(token)
        idx += 1
    return normalized


def main(argv: list[str] | None = None) -> int:
    """命令行主入口，返回进程退出码。"""
    parser = _build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_normalize_rail_limits_argv(raw_argv))
    if args.command == "convert":  # 状态：分派 convert 子命令
        return _run_convert(args)
    if args.command == "verify":  # 状态：分派 verify 子命令
        return _run_verify()
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
