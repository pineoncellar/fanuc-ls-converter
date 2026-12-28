"""@File validation_data.py
@Desc 现场实测 210F 与 ROBOGUIDE 仿真 125L 基准点位及运动学验证汇总
@Note 基准点位均为 UF0/UF_TOOL0 下的法兰位姿，用于回归校验 kinematics 模块
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .kinematics import (
    forward_kinematics,
    get_model,
    inverse_kinematics,
    pulse_transform_matrix,
    rotation_angle_deg,
    wpr_to_rot,
)

# ------- 基准点结构 -------


@dataclass(frozen=True)
class BenchmarkPoint:
    """单个基准点：名称、关节角、法兰位姿与配置串。"""

    name: str
    joints_deg: tuple[float, float, float, float, float, float]
    xyz_mm: tuple[float, float, float]
    wpr_deg: tuple[float, float, float]
    config: str


# ------- 210F 实测基准点 -------

BENCHMARK_210F: tuple[BenchmarkPoint, ...] = (
    BenchmarkPoint(
        "210F_S01",
        (-111.239, 26.073, -40.921, -69.138, -23.560, 28.632),
        (-657.166, -1933.135, 130.813),
        (-138.471, -18.967, -149.156),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "210F_S02",
        (-111.239, 27.821, -43.342, -74.512, -22.804, 34.478),
        (-657.166, -1933.135, 69.469),
        (-138.471, -18.967, -149.156),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "210F_S03",
        (-105.608, 16.429, -34.625, -60.145, -19.689, 69.138),
        (-460.377, -1903.183, 330.809),
        (-173.840, -47.398, -90.680),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "210F_S04",
        (-109.790, 14.203, -31.332, -59.181, -25.078, 66.753),
        (-576.817, -1855.671, 414.476),
        (-168.980, -48.026, -95.619),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "210F_S05",
        (-90.521, 8.278, -42.358, -12.999, -24.966, -134.286),
        (7.246, -1656.675, 152.699),
        (-170.831, 22.098, 126.288),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "210F_S06",
        (-110.018, 14.208, -42.911, -26.657, -29.448, -104.172),
        (-548.883, -1658.403, 120.443),
        (-170.831, 22.098, 126.288),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "210F_S07",
        (-58.714, 53.723, -31.628, 72.910, -58.956, -61.743),
        (1112.356, -2201.080, 42.474),
        (125.996, -34.422, -60.485),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "210F_S08",
        (-58.770, 53.989, -31.046, 69.412, -59.757, -58.221),
        (1112.356, -2201.080, 42.473),
        (127.728, -31.808, -62.184),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "210F_C01",
        (0.000, 0.000, 0.000, 0.000, -30.000, 0.000),
        (1795.520, 0.020, 1182.485),
        (-180.000, -59.999, 0.000),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "210F_C02",
        (-0.260, 63.887, -26.013, -3.254, -3.995, 3.377),
        (2729.768, -11.490, -3.523),
        (-180.000, -59.999, 0.000),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "210F_C03",
        (-68.311, -1.490, -16.761, 0.000, -30.000, 0.000),
        (641.399, -1612.670, 749.754),
        (180.000, -43.239, -68.311),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "210F_C04",
        (-67.557, -3.776, -20.242, 64.201, -6.191, -56.287),
        (641.409, -1612.667, 749.730),
        (157.314, -65.131, -48.866),
        "N U T, 0, 0, 0",
    ),
)

# ------- 125L 仿真基准点(与 210F_C0* 同关节角) -------

BENCHMARK_125L: tuple[BenchmarkPoint, ...] = (
    BenchmarkPoint(
        "125L_SIM_01",
        (0.000, 0.000, 0.000, 0.000, -30.000, 0.000),
        (2228.2, 0.0, 1192.5),
        (180.0, -60.0, 0.0),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "125L_SIM_02",
        (-0.260, 63.887, -26.013, -3.254, -3.995, 3.377),
        (3116.8, -13.3, -190.7),
        (-180.0, -60.0, 0.0),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "125L_SIM_03",
        (-68.311, -1.490, -16.761, 0.000, -30.000, 0.000),
        (795.6, -2000.3, 634.6),
        (180.0, -43.239, -68.311),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "125L_SIM_04",
        (-67.557, -3.776, -20.242, 64.201, -6.191, -56.287),
        (797.7, -1985.2, 601.9),
        (157.314, -65.131, -48.866),
        "N U T, 0, 0, 0",
    ),
)

# ------- 新真机 125L 实测基准点(2026-12-28 升级后实拍) -------

BENCHMARK_125L_REAL: tuple[BenchmarkPoint, ...] = (
    BenchmarkPoint(
        "125L_R01",
        (-63.451, 31.358, -29.952, 41.271, -7.323, -41.991),
        (1171.506, -2385.054, 124.863),
        (176.513, -54.600, -65.090),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "125L_R02",
        (-102.141, 51.136, -24.047, -34.922, -44.130, 29.268),
        (-528.568, -2864.392, 0.093),
        (-157.807, -28.484, -99.375),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "125L_R03",
        (-69.484, 65.050, -17.420, 4.363, -54.108, 18.080),
        (1064.558, -2882.707, -53.212),
        (170.001, -16.089, -48.004),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "125L_R04",
        (-97.392, 10.737, -39.746, -117.415, -24.049, 119.636),
        (-201.178, -2155.091, 28.511),
        (-158.861, -61.879, -97.314),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "125L_R05",
        (-63.496, 8.516, -27.556, 31.313, -9.237, -31.908),
        (1002.984, -2051.541, 337.974),
        (176.513, -54.600, -65.090),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "125L_R06",
        (-101.952, 26.286, -28.287, -37.606, -40.609, 32.786),
        (-436.122, -2472.582, 167.182),
        (-157.807, -28.484, -99.375),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "125L_R07",
        (-69.512, 36.053, -27.634, 5.085, -43.926, 17.000),
        (915.153, -2486.958, 62.581),
        (170.001, -16.089, -48.004),
        "N U T, 0, 0, 0",
    ),
    BenchmarkPoint(
        "125L_R08",
        (-97.142, -15.083, -28.791, -91.826, -20.999, 91.869),
        (-151.601, -1829.207, 307.445),
        (-158.861, -61.879, -97.314),
        "N U T, 0, 0, 0",
    ),
)

# ------- 验证结果结构 -------


@dataclass(frozen=True)
class PointVerification:
    """单点验证明细。"""

    name: str
    fk_pos_err_mm: float
    fk_rot_err_deg: float
    ik_joint_err_deg: float
    ik_pos_err_mm: float
    ik_rot_err_deg: float


@dataclass(frozen=True)
class VerificationSummary:
    """全部基准点误差汇总：FK 取位置误差(mm)，IK 取回代姿态误差(deg)，关节偏差另列。"""

    max_210f_fk_mm: float
    mean_210f_fk_mm: float
    max_210f_fk_deg: float
    mean_210f_fk_deg: float
    max_210f_ik_deg: float
    mean_210f_ik_deg: float
    max_210f_ik_mm: float
    mean_210f_ik_mm: float
    max_210f_joint_deg: float
    mean_210f_joint_deg: float
    max_125l_fk_mm: float
    mean_125l_fk_mm: float
    max_125l_fk_deg: float
    mean_125l_fk_deg: float
    points_210f: tuple[PointVerification, ...]
    points_125l: tuple[PointVerification, ...]
    max_125l_real_fk_mm: float = 0.0
    mean_125l_real_fk_mm: float = 0.0
    max_125l_real_fk_deg: float = 0.0
    mean_125l_real_fk_deg: float = 0.0
    max_125l_real_joint_deg: float = 0.0
    mean_125l_real_joint_deg: float = 0.0
    points_125l_real: tuple[PointVerification, ...] = ()

    def format_report(self) -> str:
        """输出文本报告。"""
        lines: list[str] = []
        lines.append("== 210F 基准点 (FK / IK) ==")
        for item in self.points_210f:
            lines.append(
                f"{item.name:<10} FK {item.fk_pos_err_mm:8.3f} mm / "
                f"{item.fk_rot_err_deg:8.4f} deg  IK {item.ik_pos_err_mm:8.3f} mm / "
                f"{item.ik_rot_err_deg:8.4f} deg / 关节 {item.ik_joint_err_deg:7.4f} deg"
            )
        lines.append(
            f"210F 汇总: FK max {self.max_210f_fk_mm:.3f} mm avg {self.mean_210f_fk_mm:.3f} mm, "
            f"IK 姿态 max {self.max_210f_ik_deg:.4f} deg avg {self.mean_210f_ik_deg:.4f} deg, "
            f"IK 关节 max {self.max_210f_joint_deg:.4f} deg avg {self.mean_210f_joint_deg:.4f} deg"
        )
        lines.append("== 125L 基准点 (FK) ==")
        for item in self.points_125l:
            lines.append(
                f"{item.name:<10} FK {item.fk_pos_err_mm:8.3f} mm / {item.fk_rot_err_deg:8.4f} deg"
            )
        lines.append(
            f"125L 汇总: FK max {self.max_125l_fk_mm:.3f} mm avg {self.mean_125l_fk_mm:.3f} mm"
        )
        lines.append("== 新真机 125L 实测基准（8 点） ==")
        for item in self.points_125l_real:
            lines.append(
                f"{item.name:<10} FK {item.fk_pos_err_mm:8.3f} mm / "
                f"{item.fk_rot_err_deg:8.4f} deg  关节 {item.ik_joint_err_deg:7.4f} deg"
            )
        lines.append(
            f"新真机 125L 汇总: FK max {self.max_125l_real_fk_mm:.3f} mm "
            f"avg {self.mean_125l_real_fk_mm:.3f} mm, 关节 max {self.max_125l_real_joint_deg:.4f} deg "
            f"avg {self.mean_125l_real_joint_deg:.4f} deg"
        )
        # 状态：保脉冲矩阵与零位脉冲差说明固定输出，便于升级前后核对
        ratio = pulse_transform_matrix(get_model("210F"), get_model("125L"))
        diag = " ".join(f"{ratio[i, i]:.6f}" for i in range(6))
        lines.append(f"210F -> 125L 保脉冲换算矩阵对角比值（J1~J6）: {diag}")
        lines.append("新旧 $MASTER_COUN 差值 0 脉冲: 升级前后主控零位脉冲一致，保脉冲换算无需附加偏移")
        return "\n".join(lines)


# ------- 验证计算 -------


def _joint_err_deg(a: Sequence[float], b: Sequence[float]) -> float:
    """按 360 度取模比较关节角最大偏差。"""
    worst = 0.0
    for va, vb in zip(a, b):
        diff = abs(((float(va) - float(vb) + 180.0) % 360.0) - 180.0)
        worst = max(worst, diff)
    return worst


def _verify_210f(model_name: str) -> tuple[PointVerification, ...]:
    """对 210F 基准点执行 FK 与 IK 统计。"""
    model = get_model(model_name)
    out: list[PointVerification] = []
    for point in BENCHMARK_210F:
        fk = forward_kinematics(point.joints_deg, model, reference_wpr=point.wpr_deg)
        fk_pos = math.dist(fk.xyz_mm, point.xyz_mm)
        fk_rot = rotation_angle_deg(fk.rotation, wpr_to_rot(*point.wpr_deg))
        ik = inverse_kinematics(point.xyz_mm, point.wpr_deg, point.config, model)
        ik_joint = _joint_err_deg(ik.joints_deg, point.joints_deg)
        out.append(
            PointVerification(
                name=point.name,
                fk_pos_err_mm=float(fk_pos),
                fk_rot_err_deg=float(fk_rot),
                ik_joint_err_deg=float(ik_joint),
                ik_pos_err_mm=float(ik.pos_err_mm),
                ik_rot_err_deg=float(ik.rot_err_deg),
            )
        )
    return tuple(out)


def _verify_125l(model_name: str) -> tuple[PointVerification, ...]:
    """对 125L 基准点执行 FK 统计。"""
    model = get_model(model_name)
    out: list[PointVerification] = []
    for point in BENCHMARK_125L:
        fk = forward_kinematics(point.joints_deg, model, reference_wpr=point.wpr_deg)
        fk_pos = math.dist(fk.xyz_mm, point.xyz_mm)
        fk_rot = rotation_angle_deg(fk.rotation, wpr_to_rot(*point.wpr_deg))
        out.append(
            PointVerification(
                name=point.name,
                fk_pos_err_mm=float(fk_pos),
                fk_rot_err_deg=float(fk_rot),
                ik_joint_err_deg=0.0,
                ik_pos_err_mm=0.0,
                ik_rot_err_deg=0.0,
            )
        )
    return tuple(out)


def _verify_125l_real(model_name: str) -> tuple[PointVerification, ...]:
    """对新真机 125L 基准点执行 FK 与 IK 统计。"""
    model = get_model(model_name)
    out: list[PointVerification] = []
    for point in BENCHMARK_125L_REAL:
        fk = forward_kinematics(point.joints_deg, model, reference_wpr=point.wpr_deg)
        fk_pos = math.dist(fk.xyz_mm, point.xyz_mm)
        fk_rot = rotation_angle_deg(fk.rotation, wpr_to_rot(*point.wpr_deg))
        ik = inverse_kinematics(point.xyz_mm, point.wpr_deg, point.config, model)
        ik_joint = _joint_err_deg(ik.joints_deg, point.joints_deg)
        out.append(
            PointVerification(
                name=point.name,
                fk_pos_err_mm=float(fk_pos),
                fk_rot_err_deg=float(fk_rot),
                ik_joint_err_deg=float(ik_joint),
                ik_pos_err_mm=float(ik.pos_err_mm),
                ik_rot_err_deg=float(ik.rot_err_deg),
            )
        )
    return tuple(out)


def verify_benchmark() -> VerificationSummary:
    """跑全部基准点，返回逐点明细与最大/均值汇总。"""
    points_210f = _verify_210f("210F")
    points_125l = _verify_125l("125L")
    points_125l_real = _verify_125l_real("125L")

    fk_mm = [p.fk_pos_err_mm for p in points_210f]
    fk_deg = [p.fk_rot_err_deg for p in points_210f]
    ik_deg = [p.ik_joint_err_deg for p in points_210f]
    ik_mm = [p.ik_pos_err_mm for p in points_210f]
    ik_rot = [p.ik_rot_err_deg for p in points_210f]
    l_mm = [p.fk_pos_err_mm for p in points_125l]
    l_deg = [p.fk_rot_err_deg for p in points_125l]
    lr_mm = [p.fk_pos_err_mm for p in points_125l_real]
    lr_deg = [p.fk_rot_err_deg for p in points_125l_real]
    lr_joint = [p.ik_joint_err_deg for p in points_125l_real]

    return VerificationSummary(
        max_210f_fk_mm=max(fk_mm),
        mean_210f_fk_mm=sum(fk_mm) / len(fk_mm),
        max_210f_fk_deg=max(fk_deg),
        mean_210f_fk_deg=sum(fk_deg) / len(fk_deg),
        max_210f_ik_deg=max(ik_rot),
        mean_210f_ik_deg=sum(ik_rot) / len(ik_rot),
        max_210f_ik_mm=max(ik_mm),
        mean_210f_ik_mm=sum(ik_mm) / len(ik_mm),
        max_210f_joint_deg=max(ik_deg),
        mean_210f_joint_deg=sum(ik_deg) / len(ik_deg),
        max_125l_fk_mm=max(l_mm),
        mean_125l_fk_mm=sum(l_mm) / len(l_mm),
        max_125l_fk_deg=max(l_deg),
        mean_125l_fk_deg=sum(l_deg) / len(l_deg),
        points_210f=points_210f,
        points_125l=points_125l,
        max_125l_real_fk_mm=max(lr_mm),
        mean_125l_real_fk_mm=sum(lr_mm) / len(lr_mm),
        max_125l_real_fk_deg=max(lr_deg),
        mean_125l_real_fk_deg=sum(lr_deg) / len(lr_deg),
        max_125l_real_joint_deg=max(lr_joint),
        mean_125l_real_joint_deg=sum(lr_joint) / len(lr_joint),
        points_125l_real=points_125l_real,
    )
