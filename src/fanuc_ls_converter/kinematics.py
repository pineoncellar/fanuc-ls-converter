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


# ------- 目标限位与互锁 -------

# 应用安全裕度时收缩的轴索引：J1/J2/J3/J5
_MARGIN_SHRINK_AXES = (0, 1, 2, 4)


def j3_interlock_range(j2_deg: float, model: RobotModel) -> tuple[float, float] | None:
    """125L 按 J2 角度给出 J3 互锁允许区间，其它机型返回 None。"""
    if model.name != "125L":  # 状态：仅 125L 存在 J2/J3 互锁
        return None
    j2 = float(j2_deg)
    hi = 180.0 - max(0.0, j2)
    if j2 <= 17.36:  # 状态：低角度段为斜率 -1 的直线
        lo = -79.0 - j2
    elif j2 >= 76.0:  # 状态：超过最高节点取末端下限
        lo = -120.72
    else:  # 状态：节点间分段线性插值
        nodes = (
            (17.36, -96.31),
            (23.66, -99.98),
            (34.78, -106.00),
            (49.85, -112.99),
            (72.14, -119.98),
            (76.00, -120.72),
        )
        lo = nodes[-1][1]
        for (x0, y0), (x1, y1) in zip(nodes, nodes[1:]):
            if j2 <= x1:
                lo = y0 + (y1 - y0) * (j2 - x0) / (x1 - x0)
                break
    return (float(lo), float(hi))


def check_joint_limits(
    joints_deg: Sequence[float],
    model: RobotModel,
    *,
    margin_deg: float = 0.0,
    include_interlock: bool = True,
) -> tuple[str, ...]:
    """检查单轴软限位与 J2/J3 互锁，返回可读中文告警元组。"""
    margin = max(0.0, float(margin_deg))
    out: list[str] = []
    for idx, (lo, hi) in enumerate(model.limits_deg):
        if margin > 0.0 and idx in _MARGIN_SHRINK_AXES:  # 状态：关键轴留安全裕度
            eff_lo, eff_hi = lo + margin, hi - margin
        else:  # 状态：J4/J6 保持原限位检查
            eff_lo, eff_hi = lo, hi
        val = float(joints_deg[idx])
        if val < eff_lo - 1e-6 or val > eff_hi + 1e-6:
            over = val - eff_hi if val > eff_hi else eff_lo - val
            out.append(
                f"{model.name} J{idx + 1}={val:.3f} 超出软限位 [{eff_lo:.2f}, {eff_hi:.2f}] (超限 {over:.3f}°)"
            )
    if include_interlock:  # 状态：125L 追加 J2/J3 互锁检查
        rng = j3_interlock_range(float(joints_deg[1]), model)
        if rng is not None:
            eff_lo = rng[0] + margin
            eff_hi = rng[1] - margin
            j3 = float(joints_deg[2])
            if j3 < eff_lo - 1e-6 or j3 > eff_hi + 1e-6:
                out.append(
                    f"{model.name} J2/J3 互锁超限: J2={float(joints_deg[1]):.3f}, "
                    f"J3={j3:.3f} 超出 [{eff_lo:.2f}, {eff_hi:.2f}]"
                )
    return tuple(out)


def _fallback_wrist_shift(value: float, lo_deg: float, hi_deg: float) -> int:
    """极值点回退到最接近允许区间的整圈数。"""
    center = int(round(-value / 360.0))
    best_s = center
    best_dist = math.inf
    for shift in range(center - 2, center + 3):  # 状态：在就近折叠附近找最小越界距离
        moved = value + 360.0 * shift
        if lo_deg - 1e-6 <= moved <= hi_deg + 1e-6:
            dist = 0.0
        else:
            dist = min(abs(moved - lo_deg), abs(moved - hi_deg))
        if dist < best_dist or (dist == best_dist and abs(shift) < abs(best_s)):
            best_dist = dist
            best_s = shift
    return int(best_s)


def unwind_wrist_axis_sequence(
    values_deg: Sequence[float],
    is_linear_move: Sequence[bool],
    *,
    lo_deg: float = -360.0,
    hi_deg: float = 360.0,
) -> tuple[int, ...]:
    """用 Viterbi 动态规划为腕轴序列选择整圈偏移，保持限位内且轨迹平滑。"""
    vals = [float(v) for v in values_deg]
    count = len(vals)
    if count == 0:  # 状态：空序列直接返回
        return ()
    linear = [
        bool(is_linear_move[i]) if i < len(is_linear_move) else False
        for i in range(count)
    ]
    eps = 1e-6
    if all(lo_deg - eps <= v <= hi_deg + eps for v in vals):  # 状态：全部已在限位内无需解绕
        return tuple(0 for _ in vals)

    base_shifts = (-2, -1, 0, 1, 2)
    candidates: list[list[int]] = []
    for val in vals:
        valid = [s for s in base_shifts if lo_deg - eps <= val + 360.0 * s <= hi_deg + eps]
        if not valid:  # 状态：极端值回退到就近整圈折叠
            valid = [_fallback_wrist_shift(val, lo_deg, hi_deg)]
        candidates.append(valid)

    dp: list[list[float]] = [[math.inf] * len(item) for item in candidates]
    prev: list[list[int]] = [[-1] * len(item) for item in candidates]
    for k, shift in enumerate(candidates[0]):
        dp[0][k] = 0.2 * abs(shift)
    for i in range(1, count):
        d_orig = vals[i] - vals[i - 1]
        for k, shift in enumerate(candidates[i]):
            single_cost = 0.2 * abs(shift)
            best_cost = math.inf
            best_prev = -1
            for pk, prev_shift in enumerate(candidates[i - 1]):
                if dp[i - 1][pk] == math.inf:
                    continue
                if shift == prev_shift:
                    trans = 0.0
                elif linear[i]:  # 状态：L/C 段禁止切圈
                    trans = 1e7
                else:
                    d_new = (vals[i] + 360.0 * shift) - (vals[i - 1] + 360.0 * prev_shift)
                    trans = abs(d_new) - abs(d_orig) + 30.0 * abs(shift - prev_shift)
                    if abs(d_new) > 180.0 and abs(d_new) > abs(d_orig) + 1.0:
                        trans += 500.0 + 4.0 * (abs(d_new) - 180.0)
                total = dp[i - 1][pk] + trans + single_cost
                if total < best_cost:
                    best_cost = total
                    best_prev = pk
            dp[i][k] = best_cost
            prev[i][k] = best_prev

    last_k = min(range(len(candidates[-1])), key=lambda k: dp[-1][k])
    shifts = [0] * count
    k = last_k
    for i in range(count - 1, -1, -1):  # 状态：回溯最优整圈序列
        shifts[i] = candidates[i][k]
        k = prev[i][k]
    return tuple(shifts)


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


# ------- 扫描球偏置与风险估算 -------

# 标定 710 mm 扫描球杠杆偏置：仅用于风险估算，不改任何输出点位坐标
DEFAULT_SCANNER_OFFSET_MM: tuple[float, float, float] = (-433.43, 0.08, 561.80)

# 外部导轨默认安全行程收紧在控制柜软限位 [-100, 3500] 内侧，
# 防止 L1_RAIL/L2_POSE 把导轨推到端部机械硬限位触发 SRVO-023 (G:3 A:1)
DEFAULT_RAIL_LIMITS_MM: tuple[float, float] = (-50.0, 3450.0)


def estimate_scanner_shift_mm(
    joints_before: Sequence[float],
    joints_after: Sequence[float],
    model: RobotModel,
    *,
    rail_delta_mm: float = 0.0,
    rail_axis_sign: float = 1.0,
    uframe_xyzwpr: Sequence[float] | None = None,
    utool_xyzwpr: Sequence[float] | None = None,
    scanner_offset_mm: Sequence[float] = DEFAULT_SCANNER_OFFSET_MM,
) -> tuple[float, float, float, float]:
    """估算腕心与 710 mm 扫描球位移及径向/垂向变化。"""
    fk0 = forward_kinematics(
        joints_before,
        model,
        uframe_xyzwpr=uframe_xyzwpr,
        utool_xyzwpr=utool_xyzwpr,
    )
    fk1 = forward_kinematics(
        joints_after,
        model,
        uframe_xyzwpr=uframe_xyzwpr,
        utool_xyzwpr=utool_xyzwpr,
    )
    wc0 = np.asarray(fk0.wrist_centre_mm, dtype=float)
    wc1 = np.asarray(fk1.wrist_centre_mm, dtype=float)
    fl0 = np.asarray(fk0.xyz_mm, dtype=float)
    fl1 = np.asarray(fk1.xyz_mm, dtype=float)
    if uframe_xyzwpr is None:  # 状态：无用户系时按导轨位移抵消世界系 X
        comp = float(rail_axis_sign) * float(rail_delta_mm)
        wc1 = wc1 + np.array([comp, 0.0, 0.0])
        fl1 = fl1 + np.array([comp, 0.0, 0.0])
    off = np.asarray(scanner_offset_mm, dtype=float)
    wrist_shift = float(np.linalg.norm(wc1 - wc0))
    scanner_shift = float(
        np.linalg.norm((fl1 + fk1.rotation @ off) - (fl0 + fk0.rotation @ off))
    )
    radial_out = float(abs(fl1[1]) - abs(fl0[1]))
    dz = float(fl1[2] - fl0[2])
    return (wrist_shift, scanner_shift, radial_out, dz)


@dataclass(frozen=True)
class LinearSegmentSingularity:
    """L 直线段中段腕部奇异点检测与 WJNT 偏差仿真结果。"""

    min_abs_j5_deg: float
    min_t: float
    wjnt_flange_dev_mm: float
    wjnt_scanner_dev_mm: float
    wjnt_max_rot_dev_deg: float
    rs_world_min_j5_deg: float | None = None
    slerp_min_j5_deg: float | None = None
    mid_limit_axes: tuple[str, ...] = ()
    wjnt_mid_limit_axes: tuple[str, ...] = ()
    turn_mismatch_deg: tuple[float, float] = (0.0, 0.0)
    needs_wjnt_reason: str | None = None


def _axis_angle_rad(rel: np.ndarray) -> tuple[np.ndarray | None, float]:
    """旋转矩阵差转为轴角，近零角返回 None。"""
    cos_val = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    skew = 0.5 * np.array(
        [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]],
        dtype=float,
    )
    sin_val = float(np.linalg.norm(skew))
    angle = math.atan2(sin_val, cos_val)
    if sin_val < 1e-12:  # 状态：近零角或 180 度需特殊处理
        if cos_val > 0.0:
            return (None, 0.0)
        sym = 0.5 * (rel + np.eye(3, dtype=float))
        axis = sym[:, int(np.argmax(np.diag(sym)))]
        norm = float(np.linalg.norm(axis))
        if norm < 1e-9:  # 状态：退化时取 X 轴
            axis = np.array([1.0, 0.0, 0.0])
        else:
            axis = axis / norm
        return (axis, angle)
    return (skew / sin_val, angle)


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    """由单位轴与角度生成旋转矩阵。"""
    kx, ky, kz = (float(axis[0]), float(axis[1]), float(axis[2]))
    k_mat = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=float
    )
    return (
        np.eye(3, dtype=float)
        + math.sin(angle) * k_mat
        + (1.0 - math.cos(angle)) * (k_mat @ k_mat)
    )


def _slerp_rotation(r0: np.ndarray, r1: np.ndarray, t: float) -> np.ndarray:
    """旋转矩阵轴角 SLERP 插值。"""
    axis, angle = _axis_angle_rad(r0.T @ r1)
    if axis is None or abs(angle) < 1e-12:  # 状态：无相对旋转直接返回起点
        return np.asarray(r0, dtype=float).copy()
    return np.asarray(r0, dtype=float) @ _rodrigues(axis, angle * float(t))


def _rs_world_z_rotation(r0: np.ndarray, r1: np.ndarray, t: float) -> np.ndarray:
    """RS WORLD 双角姿态插补：先对齐接近轴 Z，再绕局部 Z 补自转角。"""
    mat0 = np.asarray(r0, dtype=float)
    mat1 = np.asarray(r1, dtype=float)
    tt = float(t)
    z0 = mat0[:, 2]
    z1 = mat1[:, 2]
    cross = np.cross(z0, z1)
    norm = float(np.linalg.norm(cross))
    dot = float(np.clip(np.dot(z0, z1), -1.0, 1.0))
    if norm < 1e-9:  # 状态：接近轴共线，区分反向翻转与同向零旋转
        if dot < 0.0:
            axis: np.ndarray | None = mat0[:, 0]
            angle = math.pi
        else:
            axis = None
            angle = 0.0
    else:  # 状态：沿大圆最短路径旋转接近轴
        axis = cross / norm
        angle = math.atan2(norm, dot)
    if axis is None:  # 状态：接近轴已同向，无需中间旋转
        r_mid = np.eye(3, dtype=float)
    else:
        r_mid = _rodrigues(axis, angle * tt)
    r_aligned = r_mid @ mat0
    rel = r_aligned.T @ mat1
    phi = math.atan2(float(rel[1, 0]), float(rel[0, 0]))
    return r_aligned @ _rodrigues(np.array([0.0, 0.0, 1.0], dtype=float), phi * tt)


def _limit_axis_tags(warnings: Sequence[str]) -> list[str]:
    """从 check_joint_limits 告警中提取轴标签，去重保序。"""
    tags: list[str] = []
    for msg in warnings:
        if "互锁" in msg:  # 状态：互锁告警归为统一标签
            tag = "J2/J3互锁"
        else:
            match = re.search(r"(J[1-6])=", msg)
            if match is None:
                continue
            tag = match.group(1)
        if tag not in tags:
            tags.append(tag)
    return tags


def _solve_wjnt_j123(
    target_xyz: np.ndarray,
    wrist_joints: Sequence[float],
    init_j123: Sequence[float],
    model: RobotModel,
    cfg: FanucConfig,
    *,
    iterations: int = 6,
) -> tuple[float, float, float, float, float, float] | None:
    """WJNT 仿真：固定 J4/J5/J6，用不动点迭代求 J1/J2/J3 保持法兰 XYZ。"""
    j4, j5, j6 = float(wrist_joints[0]), float(wrist_joints[1]), float(wrist_joints[2])
    j1, j2, j3 = float(init_j123[0]), float(init_j123[1]), float(init_j123[2])
    arm_len = math.hypot(model.d4_mm, model.a3_mm)
    denom = 2.0 * model.a2_mm * arm_len
    ftilt = math.atan2(model.a3_mm, model.d4_mm)
    for _ in range(max(1, iterations)):  # 状态：每步迭代收敛 J1/J2/J3
        rot = (
            _rot_z(math.radians(j1))
            @ _rot_y(math.radians(90.0 - j3))
            @ _rot_z(math.radians(180.0 - j4))
            @ _rot_y(math.radians(j5))
            @ _rot_z(math.radians(-j6))
        )
        wc = target_xyz - model.d6_mm * rot[:, 2]
        wx, wy, wz = float(wc[0]), float(wc[1]), float(wc[2])
        r_xy = math.hypot(wx, wy)
        if cfg.arm == "T":  # 状态：T 分支取正半径
            rho = r_xy
            j1_rad = math.atan2(wy, wx)
        else:
            rho = -r_xy
            j1_rad = math.atan2(-wy, -wx)
        x_plan = rho - model.a1_mm
        z_plan = wz
        dist_sq = x_plan * x_plan + z_plan * z_plan
        cos_psi = (dist_sq - model.a2_mm**2 - arm_len**2) / denom
        if abs(cos_psi) > 1.0 + 1e-6:  # 状态：超臂展不可达
            return None
        cos_psi = max(-1.0, min(1.0, cos_psi))
        psi_abs = math.degrees(math.acos(cos_psi))
        psi = psi_abs if cfg.elbow == "U" else -psi_abs
        psi_rad = math.radians(psi)
        alpha = model.a2_mm + arm_len * math.cos(psi_rad)
        beta = arm_len * math.sin(psi_rad)
        if dist_sq < 1e-12:  # 状态：腕心落在 J2 轴线上退化处理
            a2_rad = 0.0 if alpha >= 0.0 else math.pi
        else:
            a2_rad = math.atan2(
                alpha * x_plan - z_plan * beta, z_plan * alpha + x_plan * beta
            )
        j1_new = wrap_canonical(math.degrees(j1_rad)) + 360.0 * cfg.t1
        j1_new += 360.0 * round((float(init_j123[0]) - j1_new) / 360.0)
        j2_new = math.degrees(a2_rad)
        b_rad = a2_rad + psi_rad + ftilt
        j3_new = _norm_deg(90.0 - math.degrees(b_rad))
        j3_new += 360.0 * round((float(init_j123[2]) - j3_new) / 360.0)
        j1, j2, j3 = j1_new, j2_new, j3_new
    return (float(j1), float(j2), float(j3), j4, j5, j6)


def analyze_linear_segment_singularity(
    joints_a: Sequence[float],
    joints_b: Sequence[float],
    model: RobotModel,
    *,
    steps: int = 40,
    uframe_xyzwpr: Sequence[float] | None = None,
    utool_xyzwpr: Sequence[float] | None = None,
    scanner_offset_mm: Sequence[float] = DEFAULT_SCANNER_OFFSET_MM,
    singularity_threshold_deg: float = 5.0,
) -> LinearSegmentSingularity:
    """检测 L 直线段中段奇异、中段超限与转腕反向并仿真 WJNT 偏差。"""
    ja = [float(v) for v in joints_a]
    jb = [float(v) for v in joints_b]
    if len(ja) != 6 or len(jb) != 6:  # 状态：关节数不足直接报错
        raise KinematicsError("L 段奇异点检测需要两组 6 轴关节角")
    ja_t: tuple[float, float, float, float, float, float] = (
        ja[0], ja[1], ja[2], ja[3], ja[4], ja[5]
    )
    jb_t: tuple[float, float, float, float, float, float] = (
        jb[0], jb[1], jb[2], jb[3], jb[4], jb[5]
    )
    fka = forward_kinematics(
        ja_t, model, uframe_xyzwpr=uframe_xyzwpr, utool_xyzwpr=utool_xyzwpr
    )
    fkb = forward_kinematics(
        jb_t, model, uframe_xyzwpr=uframe_xyzwpr, utool_xyzwpr=utool_xyzwpr
    )
    cfg = fka.config
    fl0 = np.asarray(fka.xyz_mm, dtype=float)
    fl1 = np.asarray(fkb.xyz_mm, dtype=float)
    span_steps = max(1, int(steps))
    endpoint_tags: set[str] = set(_limit_axis_tags(check_joint_limits(ja_t, model)))
    endpoint_tags.update(_limit_axis_tags(check_joint_limits(jb_t, model)))
    rs_prev = list(ja_t)
    sl_prev = list(ja_t)
    rs_min = abs(float(ja_t[4]))
    sl_min = abs(float(ja_t[4]))
    rs_min_t = 0.0
    sl_min_t = 0.0
    rs_end: tuple[float, ...] | None = None
    sl_end: tuple[float, ...] | None = None
    mid_tags: list[str] = []
    for i in range(span_steps + 1):
        t = i / span_steps
        pos_arr = fl0 + (fl1 - fl0) * t
        pos = (float(pos_arr[0]), float(pos_arr[1]), float(pos_arr[2]))
        for path in ("rs", "slerp"):
            rot = (
                _rs_world_z_rotation(fka.rotation, fkb.rotation, t)
                if path == "rs"
                else _slerp_rotation(fka.rotation, fkb.rotation, t)
            )
            wpr = rot_to_wpr(rot, reference_wpr=fka.wpr_deg)
            prev = rs_prev if path == "rs" else sl_prev
            try:
                ik = inverse_kinematics(
                    pos,
                    wpr,
                    cfg,
                    model,
                    uframe_xyzwpr=uframe_xyzwpr,
                    utool_xyzwpr=utool_xyzwpr,
                    prev_joints_deg=prev,
                )
            except KinematicsError:  # 状态：不可达采样点忽略继续
                continue
            jc = [float(v) for v in ik.joints_deg]
            for ax in (3, 5):  # 状态：J4/J6 沿路径连续解绕
                while jc[ax] - prev[ax] > 180.0:
                    jc[ax] -= 360.0
                while jc[ax] - prev[ax] < -180.0:
                    jc[ax] += 360.0
            if path == "rs":
                rs_prev = jc
                if abs(jc[4]) < rs_min:
                    rs_min = abs(jc[4])
                    rs_min_t = t
                if i == span_steps:
                    rs_end = tuple(jc)
            else:
                sl_prev = jc
                if abs(jc[4]) < sl_min:
                    sl_min = abs(jc[4])
                    sl_min_t = t
                if i == span_steps:
                    sl_end = tuple(jc)
            if 1 <= i <= span_steps - 1:  # 状态：收集中段新增越限轴
                for tag in _limit_axis_tags(check_joint_limits(jc, model)):
                    if tag not in endpoint_tags and tag not in mid_tags:
                        mid_tags.append(tag)

    if rs_min <= sl_min:  # 状态：取两条路径中更小的 |J5|
        min_abs_j5 = rs_min
        min_t = rs_min_t
    else:
        min_abs_j5 = sl_min
        min_t = sl_min_t

    err_j4_candidates: list[float] = []
    err_j6_candidates: list[float] = []
    for end_j in (rs_end, sl_end):
        if end_j is None:
            continue
        err_j4_candidates.append(float(end_j[3]) - float(jb_t[3]))
        err_j6_candidates.append(float(end_j[5]) - float(jb_t[5]))
    err_j4 = max(err_j4_candidates, key=abs) if err_j4_candidates else 0.0
    err_j6 = max(err_j6_candidates, key=abs) if err_j6_candidates else 0.0
    max_turn_err = max(abs(err_j4), abs(err_j6))
    turn_mismatch = (float(err_j4), float(err_j6))

    need_wjnt_sim = (
        min_abs_j5 < float(singularity_threshold_deg)
        or bool(mid_tags)
        or max_turn_err > 30.0
    )
    max_flange_dev = 0.0
    max_scanner_dev = 0.0
    max_rot_dev = 0.0
    wjnt_tags: list[str] = []
    if need_wjnt_sim:  # 状态：按需执行 WJNT 仿真与中段限位复查
        off = np.asarray(scanner_offset_mm, dtype=float)
        wjnt_steps = 20
        init_j123 = (ja_t[0], ja_t[1], ja_t[2])
        for i in range(wjnt_steps + 1):
            t = i / wjnt_steps
            target = fl0 + (fl1 - fl0) * t
            wrist = tuple(
                ja_t[k] + (jb_t[k] - ja_t[k]) * t for k in (3, 4, 5)
            )
            joints_w = _solve_wjnt_j123(
                target, wrist, init_j123, model, cfg, iterations=6
            )
            if joints_w is None:  # 状态：不可达采样点忽略继续
                continue
            init_j123 = (joints_w[0], joints_w[1], joints_w[2])
            for tag in _limit_axis_tags(check_joint_limits(joints_w, model)):
                if tag not in wjnt_tags:
                    wjnt_tags.append(tag)
            fkw = forward_kinematics(
                joints_w, model, uframe_xyzwpr=uframe_xyzwpr, utool_xyzwpr=utool_xyzwpr
            )
            fl_w = np.asarray(fkw.xyz_mm, dtype=float)
            rot_s = _slerp_rotation(fka.rotation, fkb.rotation, t)
            max_flange_dev = max(max_flange_dev, float(np.linalg.norm(fl_w - target)))
            sc_w = fl_w + fkw.rotation @ off
            sc_s = target + rot_s @ off
            max_scanner_dev = max(max_scanner_dev, float(np.linalg.norm(sc_w - sc_s)))
            max_rot_dev = max(
                max_rot_dev, float(rotation_angle_deg(fkw.rotation, rot_s))
            )

    if min_abs_j5 < 4.0:  # 状态：按优先级判定需补 WJNT 的原因
        reason: str | None = "SINGULARITY"
    elif max_turn_err > 30.0:
        reason = "TURN_REVERSAL"
    elif mid_tags and not wjnt_tags:
        reason = "MID_LIMIT"
    else:
        reason = None

    return LinearSegmentSingularity(
        min_abs_j5_deg=float(min_abs_j5),
        min_t=float(min_t),
        wjnt_flange_dev_mm=float(max_flange_dev),
        wjnt_scanner_dev_mm=float(max_scanner_dev),
        wjnt_max_rot_dev_deg=float(max_rot_dev),
        rs_world_min_j5_deg=float(rs_min),
        slerp_min_j5_deg=float(sl_min),
        mid_limit_axes=tuple(mid_tags),
        wjnt_mid_limit_axes=tuple(wjnt_tags),
        turn_mismatch_deg=turn_mismatch,
        needs_wjnt_reason=reason,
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


# ------- 超限自动修复 -------


@dataclass(frozen=True)
class LimitRepairResult:
    """单点超限修复结果，记录修复等级、位移与说明。"""

    joints_deg: tuple[float, float, float, float, float, float]
    xyz_mm: tuple[float, float, float]
    wpr_deg: tuple[float, float, float]
    config: FanucConfig
    rail_mm: float | None
    rail_delta_mm: float
    level: str
    pos_shift_mm: float
    rot_shift_deg: float
    detail: str


def _fold_axis(value: float, lo: float, hi: float) -> float:
    """将关节角按 360 度整圈折回限位区间。"""
    val = float(value)
    if lo - 1e-9 <= val <= hi + 1e-9:  # 状态：已限位内直接返回
        return val
    if val > hi:
        val -= 360.0 * math.ceil((val - hi) / 360.0)
    else:
        val += 360.0 * math.ceil((lo - val) / 360.0)
    while val > hi + 1e-9:  # 状态：确保折叠后落在区间内
        val -= 360.0
    while val < lo - 1e-9:
        val += 360.0
    return val


def _align_fold_axis(value: float, ref: float, lo: float, hi: float) -> float:
    """在限位区间内枚举整圈，选离参考角最近的对齐值。"""
    base = _fold_axis(value, lo, hi)
    ref_val = float(ref)
    best = base
    best_dist = abs(base - ref_val)
    for shift in range(-2, 3):  # 状态：在就近折叠附近枚举合法整圈
        cand = base + 360.0 * shift
        if lo - 1e-9 <= cand <= hi + 1e-9 and abs(cand - ref_val) < best_dist:
            best = cand
            best_dist = abs(cand - ref_val)
    return best


def _clamp_axis(value: float, lo: float, hi: float, margin: float) -> float:
    """按安全裕度收缩区间后钳制关节角。"""
    eff_lo, eff_hi = lo + margin, hi - margin
    if eff_lo > eff_hi:  # 状态：裕度超过区间宽度时退化为原限位
        eff_lo, eff_hi = lo, hi
    return min(max(float(value), eff_lo), eff_hi)


def _wrist_centre_deg(
    j1: float, j2: float, j3: float, model: RobotModel
) -> tuple[float, float, float]:
    """按解析几何直接计算腕心坐标，供 J3 扫描快速评估。"""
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
    return (float(rho * math.cos(a1r)), float(rho * math.sin(a1r)), float(z))


def _joint_changes_text(old: Sequence[float], new: Sequence[float]) -> str:
    """生成关节角变化的中文片段，用于修复说明。"""
    parts: list[str] = []
    for idx in range(6):
        before = float(old[idx])
        after = float(new[idx])
        if abs(after - before) >= 5e-4:  # 状态：仅记录显示精度可见的变化
            parts.append(f"J{idx + 1} {before:.3f}° -> {after:.3f}°")
    return "，".join(parts)


def _only_j5_limited(joints: Sequence[float], model: RobotModel) -> bool:
    """判断当前超限是否仅由 J5 单轴引起。"""
    any_j5 = False
    for idx, (lo, hi) in enumerate(model.limits_deg):
        val = float(joints[idx])
        if val < lo - 1e-6 or val > hi + 1e-6:
            if idx != 4:  # 状态：其它轴超限不适用 J5 特判
                return False
            any_j5 = True
    rng = j3_interlock_range(float(joints[1]), model)
    if rng is not None:
        j3 = float(joints[2])
        if j3 < rng[0] - 1e-6 or j3 > rng[1] + 1e-6:  # 状态：互锁也超限时不走特判
            return False
    return any_j5


def repair_pose_limits(
    joints_deg: Sequence[float],
    target_model: RobotModel,
    *,
    rail_mm: float | None = None,
    rail_limits_mm: tuple[float, float] = DEFAULT_RAIL_LIMITS_MM,
    rail_axis_sign: float = 1.0,
    uframe_xyzwpr: Sequence[float] | None = None,
    utool_xyzwpr: Sequence[float] | None = None,
    reference_wpr: Sequence[float] | None = None,
    margin_deg: float = 0.2,
) -> LimitRepairResult:
    """按 L1 无损到 L2 保姿态微调的顺序自动修复目标机型超限。"""
    j0 = tuple(float(v) for v in joints_deg)
    if len(j0) != 6:  # 状态：关节数不足直接报错
        raise KinematicsError(f"关节角需要 6 个分量: {joints_deg!r}")
    j0_t: tuple[float, float, float, float, float, float] = (
        j0[0], j0[1], j0[2], j0[3], j0[4], j0[5]
    )
    ref = tuple(float(v) for v in reference_wpr) if reference_wpr is not None else None
    fk0 = forward_kinematics(
        j0_t,
        target_model,
        uframe_xyzwpr=uframe_xyzwpr,
        utool_xyzwpr=utool_xyzwpr,
        reference_wpr=ref,
    )
    if not check_joint_limits(j0_t, target_model):  # 状态：无超限直接返回
        return LimitRepairResult(
            joints_deg=j0_t,
            xyz_mm=fk0.xyz_mm,
            wpr_deg=fk0.wpr_deg,
            config=fk0.config,
            rail_mm=rail_mm,
            rail_delta_mm=0.0,
            level="NONE",
            pos_shift_mm=0.0,
            rot_shift_deg=0.0,
            detail="关节角均在目标机型限位内",
        )

    rail_lo, rail_hi = float(rail_limits_mm[0]), float(rail_limits_mm[1])
    sign = float(rail_axis_sign)
    dE1_opt: float | None = None
    if rail_mm is not None and uframe_xyzwpr is None:  # 状态：计算理想导轨位移使腕心 X 归零
        wc_model = get_model(
            target_model.name,
            d4_override=target_model.d4_mm,
            d6_override=0.0,
        )
        wc0 = forward_kinematics(j0_t, wc_model).xyz_mm
        dE1_opt = min(
            max(sign * wc0[0], rail_lo - float(rail_mm)),
            rail_hi - float(rail_mm),
        )

    def _rail_ik(dE: float) -> tuple[float, float, float, float, float, float] | None:
        """尝试按导轨位移调整目标法兰 X，返回折回限位后的关节角。"""
        new_xyz = (
            fk0.xyz_mm[0] - sign * dE,
            fk0.xyz_mm[1],
            fk0.xyz_mm[2],
        )
        cfg = fk0.config
        try:
            ik = inverse_kinematics(
                new_xyz,
                fk0.wpr_deg,
                cfg,
                target_model,
                uframe_xyzwpr=None,
                utool_xyzwpr=utool_xyzwpr,
                prev_joints_deg=j0_t,
            )
        except KinematicsError:
            return None
        if ik.pos_err_mm > 1e-2 or ik.rot_err_deg > 1e-2:  # 状态：逆解回代精度不足
            return None
        joints = list(ik.joints_deg)
        joints[3] = _align_fold_axis(joints[3], j0_t[3], *target_model.limits_deg[3])
        joints[5] = _align_fold_axis(joints[5], j0_t[5], *target_model.limits_deg[5])
        cand: tuple[float, float, float, float, float, float] = (
            joints[0], joints[1], joints[2], joints[3], joints[4], joints[5]
        )
        return cand

    def _rail_ok(dE: float, margin: float) -> tuple[float, float, float, float, float, float] | None:
        """检验导轨位移候选是否满足精度与裕度限位。"""
        if rail_mm is not None and (
            float(rail_mm) + dE < rail_lo - 1e-6 or float(rail_mm) + dE > rail_hi + 1e-6
        ):
            return None
        cand = _rail_ik(dE)
        if cand is None:
            return None
        if check_joint_limits(cand, target_model, margin_deg=margin):  # 状态：仍越限则不可用
            return None
        return cand

    def _rail_bisect(
        fail_d: float,
        ok_d: float,
        ok_joints: tuple[float, float, float, float, float, float],
        margin: float,
        steps: int,
    ) -> tuple[float, tuple[float, float, float, float, float, float]]:
        """在不可行与可行端之间二分逼近最小导轨位移。"""
        a, b = fail_d, ok_d
        best_d = ok_d
        best_j = ok_joints
        for _ in range(steps):
            mid = 0.5 * (a + b)
            cand = _rail_ok(mid, margin)
            if cand is not None:
                best_d = mid
                best_j = cand
                b = mid
            else:
                a = mid
        return (best_d, best_j)

    def _find_rail(margin: float) -> tuple[float, tuple[float, float, float, float, float, float]] | None:
        """按当前安全裕度寻找最小导轨补偿量。"""
        if dE1_opt is None or rail_mm is None:
            return None
        opt_joints = _rail_ok(dE1_opt, margin)
        if opt_joints is not None:  # 状态：理想位移可行时二分逼近最小补偿
            return _rail_bisect(0.0, dE1_opt, opt_joints, margin, 14)
        if j0_t[1] <= target_model.limits_deg[1][1]:  # 状态：仅 J2 不超过上限时尝试正负双向探测
            prev_fail = {1.0: 0.0, -1.0: 0.0}
            for mag in (20.0, 50.0, 100.0, 180.0, 280.0, 400.0, 600.0, 900.0, 1200.0):
                for direction in (1.0, -1.0):
                    dE = direction * mag
                    if float(rail_mm) + dE < rail_lo - 1e-6 or float(rail_mm) + dE > rail_hi + 1e-6:
                        continue
                    cand = _rail_ok(dE, margin)
                    if cand is not None:
                        return _rail_bisect(
                            direction * prev_fail[direction],
                            dE,
                            cand,
                            margin,
                            12,
                        )
                    prev_fail[direction] = mag
        return None

    if rail_mm is not None and uframe_xyzwpr is None:  # 状态：优先尝试 L1 导轨无损补偿
        for margin in (0.5, 0.15):
            found = _find_rail(margin)
            if found is not None:
                dE_use, joints_use = found
                new_rail = float(rail_mm) + dE_use
                fk_new = forward_kinematics(
                    joints_use,
                    target_model,
                    utool_xyzwpr=utool_xyzwpr,
                    reference_wpr=ref,
                )
                jtext = _joint_changes_text(j0_t, joints_use)
                detail = f"导轨 {float(rail_mm):.3f} -> {new_rail:.3f} mm ({dE_use:+.3f} mm)"
                if jtext:
                    detail += f"，{jtext}"
                detail += "，空间位姿 0.000 mm / 0.000° 无损"
                return LimitRepairResult(
                    joints_deg=joints_use,
                    xyz_mm=fk_new.xyz_mm,
                    wpr_deg=fk_new.wpr_deg,
                    config=fk_new.config,
                    rail_mm=new_rail,
                    rail_delta_mm=dE_use,
                    level="L1_RAIL",
                    pos_shift_mm=0.0,
                    rot_shift_deg=0.0,
                    detail=detail,
                )

    # ------- L2 保姿态微调 -------

    def _delta_out(dp_base: tuple[float, float, float]) -> tuple[float, float, float]:
        """将基坐标位移转换到用户坐标系输出方向。"""
        if uframe_xyzwpr is None:  # 状态：无用户系无需旋转
            return dp_base
        uf = [float(v) for v in uframe_xyzwpr]
        rot = wpr_to_rot(uf[3], uf[4], uf[5])
        vec = rot.T @ np.asarray(dp_base, dtype=float)
        return (float(vec[0]), float(vec[1]), float(vec[2]))

    def _solve_pose(
        start_joints: tuple[float, float, float, float, float, float],
        start_fk: FKResult,
    ) -> tuple[
        float,
        tuple[float, float, float, float, float, float],
        FKResult,
    ] | None:
        """在候选起点附近扫描 J3 并精确反解保姿态最小位移解。"""
        j_c = list(start_joints)
        for axis in (0, 1):  # 状态：先钳制 J1/J2 并保留安全裕度
            lo, hi = target_model.limits_deg[axis]
            j_c[axis] = _clamp_axis(j_c[axis], lo, hi, margin_deg)
        j3_lo, j3_hi = target_model.limits_deg[2]
        j3_lo += margin_deg
        j3_hi -= margin_deg
        rng = j3_interlock_range(j_c[1], target_model)
        if rng is not None:  # 状态：J3 有效区间合并单轴与互锁
            j3_lo = max(j3_lo, rng[0] + margin_deg)
            j3_hi = min(j3_hi, rng[1] - margin_deg)
        if j3_lo > j3_hi:
            return None
        center = float(j_c[2])
        scan_lo = max(center - 12.0, j3_lo)
        scan_hi = min(center + 12.0, j3_hi)
        if scan_lo > scan_hi:  # 状态：扫描窗口与有效区间无交时取最近边界
            scan_lo = scan_hi = j3_lo if center < j3_lo else j3_hi

        wc_c = start_fk.wrist_centre_mm

        def _score(j3_val: float) -> tuple[float, float]:
            wc = _wrist_centre_deg(j_c[0], j_c[1], j3_val, target_model)
            return (math.dist(wc, wc_c), j3_val)

        coarse = [scan_lo + (scan_hi - scan_lo) * i / 48.0 for i in range(49)]
        scored = [_score(j3) for j3 in coarse]
        best_coarse = min(scored, key=lambda item: item[0])[1]
        fine_lo = max(scan_lo, best_coarse - 0.6)
        fine_hi = min(scan_hi, best_coarse + 0.6)
        fine = [fine_lo + (fine_hi - fine_lo) * i / 24.0 for i in range(25)]
        scored.extend(_score(j3) for j3 in fine)
        scored.sort(key=lambda item: item[0])
        top: list[tuple[float, float]] = []
        seen: set[float] = set()
        for item in scored:
            key = round(item[1], 6)
            if key in seen:  # 状态：去除粗扫细扫重复点
                continue
            seen.add(key)
            top.append(item)
            if len(top) >= 8:
                break

        best_result: tuple[
            float,
            tuple[float, float, float, float, float, float],
            FKResult,
        ] | None = None
        for _, j3_val in top:
            wc_try = _wrist_centre_deg(j_c[0], j_c[1], j3_val, target_model)
            dp_base = (
                wc_try[0] - wc_c[0],
                wc_try[1] - wc_c[1],
                wc_try[2] - wc_c[2],
            )
            dp_out = _delta_out(dp_base)
            target_xyz = (
                start_fk.xyz_mm[0] + dp_out[0],
                start_fk.xyz_mm[1] + dp_out[1],
                start_fk.xyz_mm[2] + dp_out[2],
            )
            cfg = start_fk.config
            prev_joints = (
                j_c[0],
                j_c[1],
                j3_val,
                float(start_joints[3]),
                float(start_joints[4]),
                float(start_joints[5]),
            )
            try:
                ik = inverse_kinematics(
                    target_xyz,
                    start_fk.wpr_deg,
                    cfg,
                    target_model,
                    uframe_xyzwpr=uframe_xyzwpr,
                    utool_xyzwpr=utool_xyzwpr,
                    prev_joints_deg=prev_joints,
                )
            except KinematicsError:
                continue
            if ik.pos_err_mm > 1e-2 or ik.rot_err_deg > 1e-2:
                continue
            joints = list(ik.joints_deg)
            joints[3] = _align_fold_axis(
                joints[3], float(start_joints[3]), *target_model.limits_deg[3]
            )
            joints[5] = _align_fold_axis(
                joints[5], float(start_joints[5]), *target_model.limits_deg[5]
            )
            jt: tuple[float, float, float, float, float, float] = (
                joints[0], joints[1], joints[2], joints[3], joints[4], joints[5]
            )
            if check_joint_limits(jt, target_model, margin_deg=margin_deg * 0.5):
                continue
            fk_new = forward_kinematics(
                jt,
                target_model,
                uframe_xyzwpr=uframe_xyzwpr,
                utool_xyzwpr=utool_xyzwpr,
                reference_wpr=ref,
            )
            shift = math.dist(fk_new.xyz_mm, start_fk.xyz_mm)
            if best_result is None or shift < best_result[0]:
                best_result = (shift, jt, fk_new)
        return best_result

    base_solution = _solve_pose(j0_t, fk0)
    move_solution = None
    move_rail: float | None = None
    if (
        rail_mm is not None
        and uframe_xyzwpr is None
        and dE1_opt is not None
        and abs(dE1_opt) > 1.0
    ):  # 状态：理想导轨位置可解时加入 L2 候选
        rail_joints = _rail_ik(dE1_opt)
        if rail_joints is not None:
            rail_fk = forward_kinematics(
                rail_joints,
                target_model,
                utool_xyzwpr=utool_xyzwpr,
                reference_wpr=ref,
            )
            move_solution = _solve_pose(rail_joints, rail_fk)
            move_rail = float(rail_mm) + dE1_opt

    chosen: tuple[
        tuple[float, tuple[float, float, float, float, float, float], FKResult],
        float,
        float | None,
    ] | None = None
    if base_solution is not None and move_solution is not None:
        if move_solution[0] + 1.5 < base_solution[0]:  # 状态：动导轨需明显更小位移才采用
            chosen = (move_solution, dE1_opt or 0.0, move_rail)
        else:
            chosen = (base_solution, 0.0, rail_mm)
    elif base_solution is not None:
        chosen = (base_solution, 0.0, rail_mm)
    elif move_solution is not None:
        chosen = (move_solution, dE1_opt or 0.0, move_rail)

    if chosen is not None:
        (shift, joints_use, fk_new), rail_delta, rail_use = chosen
        if not (_only_j5_limited(j0_t, target_model) and shift > 50.0):
            jtext = _joint_changes_text(j0_t, joints_use)
            detail = f"{jtext}，" if jtext else ""
            if abs(float(rail_delta)) > 1e-6 and rail_mm is not None and rail_use is not None:
                # 状态：导轨有实际位移时前置导轨变化说明
                detail = (
                    f"导轨 {float(rail_mm):.3f} -> {float(rail_use):.3f} mm "
                    f"({float(rail_delta):+.3f} mm)，" + detail
                )
            detail += f"法兰偏移 {shift:.3f} mm，姿态误差 0.000°"
            return LimitRepairResult(
                joints_deg=joints_use,
                xyz_mm=fk_new.xyz_mm,
                wpr_deg=fk_new.wpr_deg,
                config=fk_new.config,
                rail_mm=rail_use,
                rail_delta_mm=float(rail_delta),
                level="L2_POSE",
                pos_shift_mm=float(shift),
                rot_shift_deg=0.0,
                detail=detail,
            )

    # ------- L2 关节钳制保底 -------

    clamp_j = list(j0_t)
    for axis in (3, 5):  # 状态：J4/J6 按整圈折回限位
        lo, hi = target_model.limits_deg[axis]
        clamp_j[axis] = _fold_axis(clamp_j[axis], lo, hi)
    clamp_j[0] = _clamp_axis(clamp_j[0], *target_model.limits_deg[0], margin_deg)
    clamp_j[1] = _clamp_axis(clamp_j[1], *target_model.limits_deg[1], margin_deg)
    clamp_j[4] = _clamp_axis(clamp_j[4], *target_model.limits_deg[4], margin_deg)
    j3_lo, j3_hi = target_model.limits_deg[2]
    j3_lo += margin_deg
    j3_hi -= margin_deg
    rng = j3_interlock_range(clamp_j[1], target_model)
    if rng is not None:  # 状态：J3 钳制同时满足互锁
        j3_lo = max(j3_lo, rng[0] + margin_deg)
        j3_hi = min(j3_hi, rng[1] - margin_deg)
    if j3_lo > j3_hi:  # 状态：互锁区间退化时回退单轴限位
        j3_lo = target_model.limits_deg[2][0] + margin_deg
        j3_hi = target_model.limits_deg[2][1] - margin_deg
    clamp_j[2] = min(max(float(clamp_j[2]), j3_lo), j3_hi)
    jt: tuple[float, float, float, float, float, float] = (
        clamp_j[0], clamp_j[1], clamp_j[2], clamp_j[3], clamp_j[4], clamp_j[5]
    )
    fk_new = forward_kinematics(
        jt,
        target_model,
        uframe_xyzwpr=uframe_xyzwpr,
        utool_xyzwpr=utool_xyzwpr,
        reference_wpr=ref,
    )
    pos_shift = math.dist(fk_new.xyz_mm, fk0.xyz_mm)
    rot_shift = rotation_angle_deg(fk0.rotation, fk_new.rotation)
    jtext = _joint_changes_text(j0_t, jt)
    detail = f"{jtext}，" if jtext else ""
    detail += f"法兰偏移 {pos_shift:.3f} mm，姿态误差 {rot_shift:.3f}°"
    return LimitRepairResult(
        joints_deg=jt,
        xyz_mm=fk_new.xyz_mm,
        wpr_deg=fk_new.wpr_deg,
        config=fk_new.config,
        rail_mm=rail_mm,
        rail_delta_mm=0.0,
        level="L2_CLAMP",
        pos_shift_mm=float(pos_shift),
        rot_shift_deg=float(rot_shift),
        detail=detail,
    )
