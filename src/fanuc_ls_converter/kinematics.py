"""@File kinematics.py
@Desc FANUC R-2000 系列解析正逆运动学与位姿/关节角转换，只依赖标准库与 numpy
@Note 坐标约定：UF0 原点为 J1 轴中心且高度对齐 J2 轴，姿态为 FANUC 固定轴 XYZ(W,P,R)
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# ------- 异常定义 -------


class KinematicsError(ValueError):
    """运动学通用异常。"""


class UnreachablePoseError(KinematicsError):
    """目标位姿超出臂展范围。"""


class ConfigParseError(KinematicsError):
    """配置字符串无法解析。"""


# ------- 机器人模型 -------


@dataclass(frozen=True)
class RobotModel:
    """机器人连杆参数与关节限位。"""

    name: str
    a1_mm: float
    a2_mm: float
    a3_mm: float
    d4_mm: float
    d6_mm: float
    limits_deg: tuple[tuple[float, float], ...]
    # 6x6 $PARAM_GROUP[1].$INTERACTION 矩阵(rad/pulse)，用于跨机型保脉冲换算
    interaction_rad_per_pulse: tuple[tuple[float, ...], ...] | None = None
    # $AXS_COUPLE[3]=-2，显示角 J3_disp = J3_motor + axs_couple_j3_j2 * J2
    axs_couple_j3_j2: float = -1.0


_LIMITS_STD = (
    (-185.0, 185.0),
    (-60.0, 76.0),
    (-132.0, 180.0),
    (-360.0, 360.0),
    (-125.0, 125.0),
    (-360.0, 360.0),
)

# 125L 实盘软限位，取自现场 sysvars.sv / rc2l.dt
_LIMITS_IC = (
    (-180.0, 180.0),
    (-60.0, 76.0),
    (-120.71, 180.0),
    (-360.0, 360.0),
    (-125.0, 125.0),
    (-360.0, 360.0),
)

# 210F 实机 sysvars.sv 的 $INTERACTION 矩阵(rad/pulse)
_INTERACTION_210F: tuple[tuple[float, ...], ...] = (
    (-5.231209e-08, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, -4.128932e-08, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 4.435703e-08, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 5.997110e-08, 0.0, 0.0),
    (0.0, 0.0, 0.0, -5.451918e-10, 6.072484e-08, 0.0),
    (0.0, 0.0, 0.0, -5.883753e-10, -6.012360e-10, 9.811913e-08),
)

# 125L 升级后 sysvars.sv 的 $INTERACTION 矩阵(rad/pulse)，与 ROBOGUIDE V9.40 差值为 0
_INTERACTION_125L: tuple[tuple[float, ...], ...] = (
    (-5.210532e-08, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, -4.812942e-08, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 5.500955e-08, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 7.584952e-08, 0.0, 0.0),
    (0.0, 0.0, 0.0, -8.900710e-10, 7.660399e-08, 0.0),
    (0.0, 0.0, 0.0, -8.584868e-10, -8.773212e-10, 1.184131e-07),
)

MODELS: dict[str, RobotModel] = {
    "210F": RobotModel(
        "210F", 312.0, 1075.0, 225.0, 1280.0, 235.0, _LIMITS_STD,
        interaction_rad_per_pulse=_INTERACTION_210F,
    ),
    "125L": RobotModel(
        "125L", 312.0, 1075.0, 225.0, 1730.0, 215.0, _LIMITS_IC,
        interaction_rad_per_pulse=_INTERACTION_125L,
    ),
    "165F": RobotModel("165F", 312.0, 1075.0, 225.0, 1280.0, 215.0, _LIMITS_STD),
    "210F_IC": RobotModel("210F_IC", 312.0, 1075.0, 225.0, 1280.0, 215.0, _LIMITS_STD),
}


def get_model(
    name: str,
    *,
    d4_override: float | None = None,
    d6_override: float | None = None,
) -> RobotModel:
    """按名称取模型（不区分大小写），可覆盖 d4/d6。"""
    key = name.strip().upper()
    if key not in MODELS:  # 状态：未知型号直接报错
        raise KinematicsError(f"未知机型: {name}")
    base = MODELS[key]
    if d4_override is None and d6_override is None:  # 状态：无覆盖时复用预设
        return base
    d4 = base.d4_mm if d4_override is None else float(d4_override)
    d6 = base.d6_mm if d6_override is None else float(d6_override)
    # 状态：覆盖 d4/d6 时透传编码器换算参数
    return RobotModel(
        base.name,
        base.a1_mm,
        base.a2_mm,
        base.a3_mm,
        d4,
        d6,
        base.limits_deg,
        interaction_rad_per_pulse=base.interaction_rad_per_pulse,
        axs_couple_j3_j2=base.axs_couple_j3_j2,
    )


# ------- 关节配置(CFG) ------


@dataclass(frozen=True)
class FanucConfig:
    """FANUC 配置串：wrist(N/F)、elbow(U/D)、arm(T/B) 与 J1/J4/J6 圈数。"""

    wrist: str
    elbow: str
    arm: str
    t1: int = 0
    t4: int = 0
    t6: int = 0

    @classmethod
    def parse(cls, text: str) -> "FanucConfig":
        """容错解析 'N U T, 0, -1, 1' 或 'NUT,0,-1,1' 等写法。"""
        if not isinstance(text, str):  # 状态：非字符串输入视为解析失败
            raise ConfigParseError(f"配置必须是字符串: {text!r}")
        raw = text.strip().upper().replace(" ", "")
        match = re.fullmatch(r"([NF])([UD])([TB]),([+-]?\d+),([+-]?\d+),([+-]?\d+)", raw)
        if match is None:  # 状态：格式不符即报错
            raise ConfigParseError(f"无法解析配置: {text!r}")
        return cls(
            wrist=match.group(1),
            elbow=match.group(2),
            arm=match.group(3),
            t1=int(match.group(4)),
            t4=int(match.group(5)),
            t6=int(match.group(6)),
        )

    def format(self) -> str:
        """输出 'N U T, 0, -1, 1' 格式。"""
        return f"{self.wrist} {self.elbow} {self.arm}, {self.t1}, {self.t4}, {self.t6}"

    def letters(self) -> str:
        """仅返回配置字母部分，便于比较分支是否变化。"""
        return f"{self.wrist}{self.elbow}{self.arm}"


def _coerce_config(config: FanucConfig | str) -> FanucConfig:
    """允许调用方直接传入配置字符串。"""
    if isinstance(config, FanucConfig):  # 状态：已是配置对象
        return config
    return FanucConfig.parse(config)


# ------- 角度与旋转矩阵工具 -------


def turn_number(deg: float) -> int:
    """关节角所属 360 度圈序号。"""
    return int(math.floor((deg + 180.0 + 1e-9) / 360.0))


def wrap_canonical(deg: float) -> float:
    """映射到 [-180, 180)，与 turn_number 互逆。"""
    return deg - 360.0 * turn_number(deg)


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def wpr_to_rot(w: float, p: float, r: float) -> np.ndarray:
    """FANUC 固定轴 XYZ 姿态转旋转矩阵 Rz(r) @ Ry(p) @ Rx(w)。"""
    return _rot_z(math.radians(r)) @ _rot_y(math.radians(p)) @ _rot_x(math.radians(w))


def rot_to_wpr(
    rotation: np.ndarray,
    *,
    reference_wpr: tuple[float, float, float] | None = None,
) -> tuple[float, float, float]:
    """旋转矩阵提取固定轴 XYZ 姿态，万向节锁与 ±180 边界按参考值处理。"""
    mat = np.asarray(rotation, dtype=float)
    sin_p = float(np.clip(-mat[2, 0], -1.0, 1.0))
    cos_p = math.hypot(mat[0, 0], mat[1, 0])
    if cos_p <= 1e-9:  # 状态：万向节锁，W 与 R 只有一个自由度
        w_deg = float(reference_wpr[0]) if reference_wpr is not None else 0.0
        if sin_p >= 0.0:  # 状态：P=+90 时 R = W - atan2(-r12, r02)
            diff = math.degrees(math.atan2(-mat[1, 2], mat[0, 2]))
            r_deg = w_deg - diff
        else:  # 状态：P=-90 时 R = atan2(-r12, -r02) - W
            r_deg = math.degrees(math.atan2(-mat[1, 2], -mat[0, 2])) - w_deg
        p_deg = 90.0 if sin_p >= 0.0 else -90.0
        w_out = wrap_canonical(w_deg)
        if (
            reference_wpr is not None
            and abs(abs(w_deg) - 180.0) < 5e-4
            and reference_wpr[0] > 0.0
        ):  # 状态：参考值在 +180 附近时保留正号，避免折回 -180
            w_out = 180.0
        return (w_out, p_deg, wrap_canonical(r_deg))

    p_deg = math.degrees(math.atan2(sin_p, cos_p))
    w_deg = math.degrees(math.atan2(mat[2, 1], mat[2, 2]))
    r_deg = math.degrees(math.atan2(mat[1, 0], mat[0, 0]))
    if reference_wpr is not None:  # 状态：±180 贴边时仅在显示精度内保持符号连续
        if abs(abs(w_deg) - 180.0) < 5e-4 and abs(w_deg - reference_wpr[0]) > 350.0:
            w_deg = -w_deg
        if abs(abs(r_deg) - 180.0) < 5e-4 and abs(r_deg - reference_wpr[2]) > 350.0:
            r_deg = -r_deg
    return (w_deg, p_deg, r_deg)


def pose_to_matrix(xyzwpr: Sequence[float]) -> np.ndarray:
    """(x, y, z, w, p, r) 转 4x4 齐次矩阵。"""
    values = [float(v) for v in xyzwpr]
    if len(values) != 6:  # 状态：位数不对立即报错
        raise KinematicsError(f"位姿需要 6 个分量: {xyzwpr!r}")
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = wpr_to_rot(values[3], values[4], values[5])
    mat[:3, 3] = values[:3]
    return mat


def _inv_pose(mat: np.ndarray) -> np.ndarray:
    """刚体 4x4 矩阵求逆。"""
    rot = mat[:3, :3]
    out = np.eye(4, dtype=float)
    out[:3, :3] = rot.T
    out[:3, 3] = -rot.T @ mat[:3, 3]
    return out


def rotation_angle_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    """两个旋转矩阵之间的夹角(度)。"""
    rel = np.asarray(r1, dtype=float).T @ np.asarray(r2, dtype=float)
    cos_val = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    skew = np.array(
        [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]],
        dtype=float,
    )
    sin_val = 0.5 * float(np.linalg.norm(skew))
    return math.degrees(math.atan2(sin_val, cos_val))


def _norm_deg(deg: float) -> float:
    """映射到 (-180, 180]，用于 J3 这类可取 +180 的关节。"""
    return deg - 360.0 * math.ceil((deg - 180.0) / 360.0)


# ------- 正解 ------


@dataclass(frozen=True)
class FKResult:
    """正解结果。"""

    xyz_mm: tuple[float, float, float]
    wpr_deg: tuple[float, float, float]
    rotation: np.ndarray
    config: FanucConfig
    wrist_centre_mm: tuple[float, float, float]
    rho_mm: float
    elbow_psi_deg: float


def forward_kinematics(
    joints_deg: Sequence[float],
    model: RobotModel,
    *,
    uframe_xyzwpr: Sequence[float] | None = None,
    utool_xyzwpr: Sequence[float] | None = None,
    reference_wpr: tuple[float, float, float] | None = None,
) -> FKResult:
    """解析正解：由关节角求位姿、腕心与配置串。"""
    joints = [float(v) for v in joints_deg]
    if len(joints) != 6:  # 状态：关节数不对立即报错
        raise KinematicsError(f"关节角需要 6 个分量: {joints_deg!r}")
    j1, j2, j3, j4, j5, j6 = joints

    a1r = math.radians(j1)
    a2r = math.radians(j2)
    b = math.radians(90.0 - j3)
    rho = (
        model.a1_mm
        + model.a2_mm * math.sin(a2r)
        + model.d4_mm * math.sin(b)
        - model.a3_mm * math.cos(b)
    )
    z = model.a2_mm * math.cos(a2r) + model.d4_mm * math.cos(b) + model.a3_mm * math.sin(b)
    wc = np.array([rho * math.cos(a1r), rho * math.sin(a1r), z], dtype=float)

    rot_flange = (
        _rot_z(a1r)
        @ _rot_y(math.radians(90.0 - j3))
        @ _rot_z(math.radians(180.0 - j4))
        @ _rot_y(math.radians(j5))
        @ _rot_z(math.radians(-j6))
    )
    pos_flange = wc + model.d6_mm * rot_flange[:, 2]

    tf = np.eye(4, dtype=float)
    tf[:3, :3] = rot_flange
    tf[:3, 3] = pos_flange
    if utool_xyzwpr is not None:  # 状态：工具坐标系生效
        tf = tf @ pose_to_matrix(utool_xyzwpr)
    if uframe_xyzwpr is not None:  # 状态：用户坐标系生效
        tf = _inv_pose(pose_to_matrix(uframe_xyzwpr)) @ tf

    rotation = tf[:3, :3].copy()
    wpr = rot_to_wpr(rotation, reference_wpr=reference_wpr)

    ftilt = math.atan2(model.a3_mm, model.d4_mm)
    psi = wrap_canonical(math.degrees(b - a2r - ftilt))
    config = FanucConfig(
        wrist="N" if j5 <= 0.0 else "F",  # 状态：现场约定 J5<=0 记 N
        elbow="U" if psi >= 0.0 else "D",  # 状态：psi>=0 记 U
        arm="T" if rho >= 0.0 else "B",  # 状态：rho>=0 记 T
        t1=turn_number(j1),
        t4=turn_number(j4),
        t6=turn_number(j6),
    )
    return FKResult(
        xyz_mm=(float(tf[0, 3]), float(tf[1, 3]), float(tf[2, 3])),
        wpr_deg=wpr,
        rotation=rotation,
        config=config,
        wrist_centre_mm=(float(wc[0]), float(wc[1]), float(wc[2])),
        rho_mm=float(rho),
        elbow_psi_deg=float(psi),
    )


# ------- 逆解 ------


@dataclass(frozen=True)
class IKResult:
    """逆解结果。"""

    joints_deg: tuple[float, float, float, float, float, float]
    config: FanucConfig
    pos_err_mm: float
    rot_err_deg: float
    singular: bool
    limit_warnings: tuple[str, ...]


def _align_turn(base_deg: float, turns: int) -> float:
    """让关节角落在指定圈号上，尽量保持原值。"""
    if turn_number(base_deg) == turns:  # 状态：圈号已一致
        return base_deg
    return wrap_canonical(base_deg) + 360.0 * turns


def _limit_warnings(joints: Sequence[float], model: RobotModel) -> tuple[str, ...]:
    """按模型限位生成越限告警。"""
    out: list[str] = []
    for idx, (lo, hi) in enumerate(model.limits_deg):
        val = float(joints[idx])
        if val < lo - 1e-6 or val > hi + 1e-6:  # 状态：越限即告警
            over = val - hi if val > hi else lo - val
            out.append(
                f"{model.name} J{idx + 1}={val:.3f} 超出软限位 [{lo:.2f}, {hi:.2f}] (超限 {over:.3f}°)"
            )
    return tuple(out)


def inverse_kinematics(
    xyz_mm: Sequence[float],
    wpr_deg: Sequence[float],
    config: FanucConfig | str,
    model: RobotModel,
    *,
    uframe_xyzwpr: Sequence[float] | None = None,
    utool_xyzwpr: Sequence[float] | None = None,
    prev_joints_deg: Sequence[float] | None = None,
) -> IKResult:
    """解析逆解：由位姿与配置串求关节角，并回代校验。"""
    cfg = _coerce_config(config)
    xyz = [float(v) for v in xyz_mm]
    wpr = [float(v) for v in wpr_deg]
    if len(xyz) != 3 or len(wpr) != 3:  # 状态：位姿分量不足立即报错
        raise KinematicsError(f"位姿分量不足: {xyz_mm!r} {wpr_deg!r}")

    tf = pose_to_matrix(xyz + wpr)
    if uframe_xyzwpr is not None:  # 状态：先回到基坐标
        tf = pose_to_matrix(uframe_xyzwpr) @ tf
    if utool_xyzwpr is not None:  # 状态：再剥离工具位姿
        tf = tf @ _inv_pose(pose_to_matrix(utool_xyzwpr))

    rot = tf[:3, :3]
    wc = tf[:3, 3] - model.d6_mm * rot[:, 2]
    wx, wy, wz = float(wc[0]), float(wc[1]), float(wc[2])

    r_xy = math.hypot(wx, wy)
    if cfg.arm == "T":  # 状态：T 分支取正半径
        rho = r_xy
        j1_rad = math.atan2(wy, wx)
    else:  # 状态：B 分支取负半径，J1 反向
        rho = -r_xy
        j1_rad = math.atan2(-wy, -wx)
    j1 = wrap_canonical(math.degrees(j1_rad)) + 360.0 * cfg.t1

    # 平面两连杆：X = rho - a1, Z = z
    x_plan = rho - model.a1_mm
    z_plan = wz
    arm_len = math.hypot(model.d4_mm, model.a3_mm)
    denom = 2.0 * model.a2_mm * arm_len
    dist_sq = x_plan * x_plan + z_plan * z_plan
    cos_psi = (dist_sq - model.a2_mm**2 - arm_len**2) / denom
    if abs(cos_psi) > 1.0 + 1e-6:  # 状态：超出臂展无法到达
        raise UnreachablePoseError(f"腕心超出臂展: cos(psi)={cos_psi:.6f}")

    cos_psi = max(-1.0, min(1.0, cos_psi))
    psi_abs = math.degrees(math.acos(cos_psi))
    psi = psi_abs if cfg.elbow == "U" else -psi_abs
    psi_rad = math.radians(psi)

    alpha = model.a2_mm + arm_len * math.cos(psi_rad)
    beta = arm_len * math.sin(psi_rad)
    if dist_sq < 1e-12:  # 状态：腕心落在 J2 轴线上，退化处理
        a2_rad = 0.0 if alpha >= 0.0 else math.pi
    else:
        a2_rad = math.atan2(alpha * x_plan - z_plan * beta, z_plan * alpha + x_plan * beta)
    j2 = math.degrees(a2_rad)
    ftilt = math.atan2(model.a3_mm, model.d4_mm)
    b_rad = a2_rad + psi_rad + ftilt
    j3 = _norm_deg(90.0 - math.degrees(b_rad))

    # 腕部求解
    m_mat = (_rot_z(math.radians(j1)) @ _rot_y(math.radians(90.0 - j3))).T @ rot
    cos_v = float(np.clip(m_mat[2, 2], -1.0, 1.0))
    abs_v = math.degrees(math.acos(cos_v))
    j5 = -abs_v if cfg.wrist == "N" else abs_v  # 状态：按 N/F 选腕部翻转分支
    sin_v = math.sin(math.radians(j5))
    singular = abs(sin_v) < 1e-6
    if not singular:  # 状态：常规腕部解算
        u_ang = math.atan2(m_mat[1, 2] / sin_v, m_mat[0, 2] / sin_v)
        w_ang = math.atan2(m_mat[2, 1] / sin_v, -m_mat[2, 0] / sin_v)
        j4 = wrap_canonical(180.0 - math.degrees(u_ang)) + 360.0 * cfg.t4
        j6 = wrap_canonical(-math.degrees(w_ang)) + 360.0 * cfg.t6
    else:  # 状态：腕部奇异，J4/J6 只有一个自由度
        base_j4 = float(prev_joints_deg[3]) if prev_joints_deg is not None else 0.0
        j4 = _align_turn(base_j4, cfg.t4) if prev_joints_deg is not None else 360.0 * cfg.t4
        if math.cos(math.radians(j5)) > 0.0:  # 状态：J5≈0，约束 j4+j6
            target_sum = 180.0 - math.degrees(math.atan2(m_mat[1, 0], m_mat[0, 0]))
            j6 = wrap_canonical(target_sum - j4) + 360.0 * cfg.t6
        else:  # 状态：J5≈180，约束 j6-j4
            target_diff = math.degrees(math.atan2(-m_mat[1, 0], -m_mat[0, 0])) - 180.0
            j6 = wrap_canonical(target_diff + j4) + 360.0 * cfg.t6

    joints = (float(j1), float(j2), float(j3), float(j4), float(j5), float(j6))

    fk = forward_kinematics(
        joints,
        model,
        uframe_xyzwpr=uframe_xyzwpr,
        utool_xyzwpr=utool_xyzwpr,
        reference_wpr=(wpr[0], wpr[1], wpr[2]),
    )
    pos_err = math.dist(fk.xyz_mm, (xyz[0], xyz[1], xyz[2]))
    rot_err = rotation_angle_deg(fk.rotation, wpr_to_rot(wpr[0], wpr[1], wpr[2]))
    return IKResult(
        joints_deg=joints,
        config=cfg,
        pos_err_mm=float(pos_err),
        rot_err_deg=float(rot_err),
        singular=singular,
        limit_warnings=_limit_warnings(joints, model),
    )


# ------- 编码器脉冲换算 -------

# 现场 sysmast.sv 实时 $SPC_COUNT 验证的 $MOSIGN 符号：J2 与其余轴反向
_MOSIGN_S = np.diag([1.0, -1.0, 1.0, 1.0, 1.0, 1.0])


def _coupling_matrix(model: RobotModel) -> np.ndarray:
    """构造轴耦合矩阵 C，单位阵仅 [2,1] 为 J3-J2 耦合系数。"""
    mat = np.eye(6, dtype=float)
    mat[2, 1] = model.axs_couple_j3_j2
    return mat


def _interaction_matrix(model: RobotModel) -> np.ndarray:
    """取模型 $INTERACTION 矩阵，缺失时抛 KinematicsError。"""
    raw = model.interaction_rad_per_pulse
    if raw is None:  # 状态：缺矩阵无法做脉冲换算
        raise KinematicsError(f"机型 {model.name} 缺少 $INTERACTION 减速比矩阵")
    mat = np.asarray(raw, dtype=float)
    if mat.shape != (6, 6):  # 状态：维度异常立即报错
        raise KinematicsError(f"机型 {model.name} 的 $INTERACTION 矩阵不是 6x6: {mat.shape}")
    return mat


def pulse_transform_matrix(source_model: RobotModel, target_model: RobotModel) -> np.ndarray:
    """保脉冲换算矩阵 T = (C_dst @ M_dst) @ inv(C_src @ M_src)。"""
    if source_model.name == target_model.name and (
        source_model.interaction_rad_per_pulse == target_model.interaction_rad_per_pulse
    ):  # 状态：同机型且矩阵一致，无需换算
        return np.eye(6, dtype=float)
    m_src = _interaction_matrix(source_model)
    m_dst = _interaction_matrix(target_model)
    c_src = _coupling_matrix(source_model)
    c_dst = _coupling_matrix(target_model)
    # 两机型 $MOSIGN 同为 [F,T,T,T,T,T]，符号矩阵 S 在 T 中严格抵消，保证电机编码器相对零位脉冲数 dP 跨机型一致
    return (c_dst @ m_dst) @ np.linalg.inv(c_src @ m_src)


def _remap_joint_tuple(values: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """把 6 维向量定长转成关节角元组。"""
    out = [float(v) for v in np.asarray(values, dtype=float).ravel()]
    return (out[0], out[1], out[2], out[3], out[4], out[5])


def remap_joints_preserve_pulses(
    source_joints_deg: Sequence[float],
    source_model: RobotModel,
    target_model: RobotModel,
    *,
    master_pulse_diff: Sequence[float] | None = None,
) -> tuple[float, float, float, float, float, float]:
    """按编码器脉冲一致把源关节角映射到目标机型关节角。"""
    joints = [float(v) for v in source_joints_deg]
    if len(joints) != 6:  # 状态：关节数不对立即报错
        raise KinematicsError(f"关节角需要 6 个分量: {source_joints_deg!r}")
    mat = pulse_transform_matrix(source_model, target_model)
    out = mat @ np.asarray(joints, dtype=float)
    if master_pulse_diff is not None:  # 状态：叠加主控零位脉冲差引起的关节偏移
        diff = [float(v) for v in master_pulse_diff]
        if len(diff) != 6:
            raise KinematicsError(f"主控脉冲差需要 6 个分量: {master_pulse_diff!r}")
        c_dst = _coupling_matrix(target_model)
        m_dst = _interaction_matrix(target_model)
        out = out + np.degrees((c_dst @ _MOSIGN_S @ m_dst) @ np.asarray(diff, dtype=float))
    return _remap_joint_tuple(out)


# ------- 端到端位姿转换 ------


@dataclass(frozen=True)
class PoseConversionResult:
    """单点位姿跨机型转换结果。"""

    joints_deg: tuple[float, float, float, float, float, float]
    source_config: FanucConfig
    ik_pos_err_mm: float
    ik_rot_err_deg: float
    target_xyz_mm: tuple[float, float, float]
    target_wpr_deg: tuple[float, float, float]
    target_config: FanucConfig
    roundtrip_joint_err_deg: float
    singular: bool
    config_changed: bool
    limit_warnings: tuple[str, ...]
    source_joints_deg: tuple[float, float, float, float, float, float] = (
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    )
    pulses_preserved: bool = False


def _joint_diff_deg(a: Sequence[float], b: Sequence[float]) -> float:
    """按 360 度取模比较关节角最大偏差。"""
    worst = 0.0
    for va, vb in zip(a, b):
        diff = abs(((float(va) - float(vb) + 180.0) % 360.0) - 180.0)
        worst = max(worst, diff)
    return worst


def convert_cartesian_pose(
    xyz_mm: Sequence[float],
    wpr_deg: Sequence[float],
    config: FanucConfig | str,
    source_model: RobotModel,
    target_model: RobotModel,
    *,
    uframe_xyzwpr: Sequence[float] | None = None,
    utool_xyzwpr: Sequence[float] | None = None,
    prev_joints_deg: Sequence[float] | None = None,
    preserve_pulses: bool = False,
    master_pulse_diff: Sequence[float] | None = None,
) -> PoseConversionResult:
    """源机型逆解 -> 目标机型正解 -> 目标机型逆解回代验证。"""
    source_cfg = _coerce_config(config)
    ik_src = inverse_kinematics(
        xyz_mm,
        wpr_deg,
        source_cfg,
        source_model,
        uframe_xyzwpr=uframe_xyzwpr,
        utool_xyzwpr=utool_xyzwpr,
        prev_joints_deg=prev_joints_deg,
    )
    source_joints = ik_src.joints_deg
    if preserve_pulses:  # 状态：保脉冲模式按耦合矩阵换算目标关节角
        target_joints = remap_joints_preserve_pulses(
            source_joints,
            source_model,
            target_model,
            master_pulse_diff=master_pulse_diff,
        )
    else:  # 状态：默认沿用源关节角
        target_joints = source_joints
    ref_wpr = (float(wpr_deg[0]), float(wpr_deg[1]), float(wpr_deg[2]))
    fk_dst = forward_kinematics(
        target_joints,
        target_model,
        uframe_xyzwpr=uframe_xyzwpr,
        utool_xyzwpr=utool_xyzwpr,
        reference_wpr=ref_wpr,
    )
    dst_cfg = fk_dst.config
    ik_dst = inverse_kinematics(
        fk_dst.xyz_mm,
        fk_dst.wpr_deg,
        dst_cfg,
        target_model,
        uframe_xyzwpr=uframe_xyzwpr,
        utool_xyzwpr=utool_xyzwpr,
        prev_joints_deg=target_joints,
    )
    warnings: list[str] = []
    for item in ik_src.limit_warnings + ik_dst.limit_warnings:
        if item not in warnings:  # 状态：告警去重
            warnings.append(item)
    return PoseConversionResult(
        joints_deg=target_joints,
        source_config=source_cfg,
        ik_pos_err_mm=ik_src.pos_err_mm,
        ik_rot_err_deg=ik_src.rot_err_deg,
        target_xyz_mm=fk_dst.xyz_mm,
        target_wpr_deg=fk_dst.wpr_deg,
        target_config=dst_cfg,
        roundtrip_joint_err_deg=_joint_diff_deg(target_joints, ik_dst.joints_deg),
        singular=ik_src.singular,
        config_changed=dst_cfg != source_cfg,  # 状态：字母或圈数任一变化即视为配置变化
        limit_warnings=tuple(warnings),
        source_joints_deg=source_joints,
        pulses_preserved=bool(preserve_pulses),
    )
