"""@File gui.py
@Desc 面向现场 Win10 的 tkinter 可视化工具，提供批量转换、单点正逆解速算与模型精度自检
@Note 仅依赖标准库 tkinter 与本包模块；子线程不直接操作 Tk 控件，全部经 root.after 回主线程
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
import tkinter as tk

from .converter import BatchConversionReport, ConvertOptions, FileConversionRecord, PointReport, convert_path
from .gui_widgets import (
    AMBER,
    AMBER_BG,
    AMBER_BORDER,
    BG_APP,
    BG_CARD,
    BG_TERM,
    BLUE,
    BLUE_BG,
    BLUE_BORDER,
    BLUE_HOVER,
    BORDER_CARD,
    FG_TERM,
    GREEN,
    GREEN_BG,
    GREEN_BORDER,
    RED,
    RED_BG,
    RED_BORDER,
    TEXT_MAIN,
    TEXT_MUTED,
    MinimalHeader,
    SlimProgressBar,
    StatusEmblem,
    apply_window_icon,
    configure_industrial_style,
    make_action_button,
)
from .kinematics import (
    FanucConfig,
    KinematicsError,
    convert_cartesian_pose,
    forward_kinematics,
    get_model,
)
from .ls_io import format_gp1_cartesian, format_gp1_joint
from .validation_data import verify_benchmark

# ------- 常量与字体 -------

WINDOW_TITLE = "FANUC 210F -> 125L .LS 转换工具"
WINDOW_GEOMETRY = "1020x680"
WINDOW_MIN_SIZE = (860, 560)
MODEL_NAMES = ("210F", "125L", "165F", "210F_IC")

FONT_UI = ("Microsoft YaHei UI", 10)
FONT_UI_BOLD = ("Microsoft YaHei UI", 10, "bold")
FONT_MONO = ("Consolas", 10)

SHOP_DISPLAY_COLUMNS = ("file", "points", "failed", "warn", "status")
OUTPUT_HINT_DEFAULT = "输出位置：选择源程序后自动生成"

# 风险等级中文映射
_RISK_CN = {"NONE": "无", "LOW": "低风险", "MEDIUM": "中风险", "HIGH": "高风险"}

# 实测示例点默认值，打开页签即可直接点算
PREFILL_INV = {
    "x": "-657.166",
    "y": "-1933.135",
    "z": "130.813",
    "w": "-138.471",
    "p": "-18.967",
    "r": "-149.156",
    "config": "N U T, 0, 0, 0",
}
PREFILL_JOINT = ("0", "0", "0", "0", "-30", "0")

TREE_COLUMNS = ("file", "prog", "points", "converted", "kept", "failed", "ik", "rt", "warn", "status")
TREE_HEADINGS = (
    ("file", "文件", 230, "w"),
    ("prog", "程序名", 90, "w"),
    ("points", "点数", 56, "center"),
    ("converted", "已转换", 60, "center"),
    ("kept", "保留", 56, "center"),
    ("failed", "失败", 56, "center"),
    ("ik", "最大IK误差(mm)", 126, "center"),
    ("rt", "最大回代(deg)", 116, "center"),
    ("warn", "告警", 56, "center"),
    ("status", "状态", 72, "center"),
)

# ------- 基础工具函数 -------


def enable_windows_dpi_awareness() -> None:
    """Windows 高分屏适配，非 Windows 或接口不可用时静默忽略。"""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # 状态：shcore 不可用则回退旧接口
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:  # 状态：旧系统也不支持时静默忽略
            pass
    try:  # 状态：设置任务栏应用模型 ID
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("pine.fanuc_ls_converter.gui.1")
    except Exception:  # 状态：旧系统不支持时静默忽略
        pass


def _parse_floats(raw: str, count: int, label: str) -> tuple[float, ...]:
    """按逗号或空白分隔解析固定个数数字。"""
    text = raw.replace(",", " ").replace("，", " ").strip()
    if not text:  # 状态：空输入直接报错
        raise ValueError(f"{label} 不能为空")
    parts = text.split()
    if len(parts) != count:  # 状态：分量个数不符直接报错
        raise ValueError(f"{label} 需要 {count} 个数字: {raw!r}")
    try:
        values = tuple(float(item) for item in parts)
    except ValueError as exc:  # 状态：含非数字直接报错
        raise ValueError(f"{label} 含非数字: {raw!r}") from exc
    return values


def _parse_optional_float(raw: str, label: str) -> float | None:
    """解析可选数值覆盖项，留空返回 None 表示沿用预设。"""
    text = raw.strip()
    if not text:  # 状态：留空即沿用预设
        return None
    try:
        return float(text)
    except ValueError as exc:  # 状态：非法数字直接报错
        raise ValueError(f"{label} 必须是数字: {raw!r}") from exc


def _parse_optional_pose(raw: str, label: str) -> tuple[float, ...] | None:
    """解析可选 X,Y,Z,W,P,R 位姿，留空返回 None 表示默认全零。"""
    if not raw.strip():  # 状态：留空按全零处理
        return None
    return _parse_floats(raw, 6, label)


def _derive_default_output(input_text: str) -> Path | None:
    """由输入路径推导默认输出目录：文件取父目录 converted，目录取 目录名_converted。"""
    raw = input_text.strip().strip('"')
    if not raw:  # 状态：空路径无默认输出
        return None
    path = Path(raw)
    if path.is_dir():  # 状态：目录模式输出到同级 _converted
        return path.parent / f"{path.name}_converted"
    if path.is_file():  # 状态：单文件模式输出到父目录 converted
        return path.parent / "converted"
    if path.suffix.lower() == ".ls":  # 状态：尚未落盘的 .LS 路径按文件推断
        return path.parent / "converted"
    return path.parent / f"{path.name}_converted"


def _point_summary_line(point: PointReport) -> str:
    """把单点报告压成一行关节角与 125L 坐标摘要。"""
    if point.joints_deg is None:  # 状态：无关节角显示占位
        joints = "无"
    else:
        joints = "(" + ", ".join(f"{v:.3f}" for v in point.joints_deg) + ")"
    if point.target_xyz_mm is not None and point.target_wpr_deg is not None:  # 状态：有目标位姿才展开
        cart = "X={:.3f} Y={:.3f} Z={:.3f} / W={:.3f} P={:.3f} R={:.3f} CFG={}".format(
            *point.target_xyz_mm, *point.target_wpr_deg, point.target_config or "-"
        )
    else:
        cart = "无"
    line = f"P[{point.index}] {point.status:<9} {point.kind:<9} J={joints} 125L {cart}"
    if point.comment:  # 状态：带注释时追加注释内容
        line += f" 注释={point.comment}"
    if point.ik_pos_err_mm is not None:  # 状态：带误差时追加 IK 与回代
        line += f" IK={point.ik_pos_err_mm:.4f}mm/RT={point.roundtrip_joint_err_deg or 0.0:.4f}deg"
    if point.repair_level:  # 状态：自动调整过的点标注修复等级
        line += f" [{point.repair_level}]"
    if abs(point.rail_delta_mm) > 1e-6:  # 状态：导轨补偿量非零时展示 GP3 增量
        line += f" ΔGP3={point.rail_delta_mm:+.3f}mm"
    if point.repair_pos_shift_mm > 1e-6:  # 状态：保姿态微调位移非零时展示
        line += f" ΔP={point.repair_pos_shift_mm:.3f}mm"
    if point.wjnt_patched:  # 状态：L 段奇异点已自动补 WJNT
        line += " [WJNT]"
    if point.risk_level != "NONE":  # 状态：非无风险时标注中文风险等级
        line += f" [{_RISK_CN.get(point.risk_level, point.risk_level)}]"
    if point.scanner_shift_est_mm > 1e-6:  # 状态：扫描球估算偏移非零时展示
        line += f" 扫描球≈{point.scanner_shift_est_mm:.1f}mm"
    if point.shift_direction:  # 状态：展示腕部与扫描球位移方向
        line += f" ({point.shift_direction})"
    return line


# ------- 主窗口 -------


class ConverterApp:
    """tkinter 主界面：三层渐进式披露（页眉 / 输入与行动 / 结果与技术日志）。"""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self._converting = False
        self._auto_output: str | None = None
        self._records: dict[str, FileConversionRecord] = {}
        self._last_report: BatchConversionReport | None = None
        self._last_inverse_text = ""
        self._selftest_ran = False
        self._icon_photo = None
        self._all_rows: list[tuple[FileConversionRecord, str, tuple]] = []
        self._filter_buttons: dict[str, tk.Button] = {}
        self._active_filter = "all"
        self._adv_open = False
        self._log_added = False
        self._log_user_override = False
        self._batch_summary_lines: list[tuple[str, str]] = []
        self._has_results = False
        self._verdict_bg_widgets: tuple[tk.Widget, ...] = ()

        self._init_vars()
        self._configure_window()
        self._build_ui()
        self.update_preset_label()
        self._apply_mode()
        self._on_output_var_changed()
        initial = [("ok", "等待转换：请选择输入路径与输出目录后点击「开始转换」。")]
        self._batch_summary_lines = initial
        self._write_text(self.detail_text, initial)

    # ------- 变量与窗口初始化 -------

    def _init_vars(self) -> None:
        """集中创建所有 StringVar/BooleanVar/DoubleVar。"""
        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.output_hint_var = tk.StringVar(value=OUTPUT_HINT_DEFAULT)
        self.mode_var = tk.StringVar(value="both")
        self.recursive_var = tk.BooleanVar(value=False)
        self.sync_var = tk.BooleanVar(value=False)
        self.convert_joint_var = tk.BooleanVar(value=False)
        self.preserve_pulses_var = tk.BooleanVar(value=True)
        self.auto_repair_var = tk.BooleanVar(value=True)
        self.emit_tp_var = tk.BooleanVar(value=True)
        self.rgx_path_var = tk.StringVar()
        self.tp_strict_var = tk.BooleanVar(value=False)
        self.rail_sign_var = tk.StringVar(value="+1.0")
        self.report_var = tk.BooleanVar(value=True)
        self.source_model_var = tk.StringVar(value="210F")
        self.target_model_var = tk.StringVar(value="125L")
        self.source_d4_var = tk.StringVar()
        self.source_d6_var = tk.StringVar()
        self.target_d4_var = tk.StringVar()
        self.target_d6_var = tk.StringVar()
        self.uframe_var = tk.StringVar()
        self.utool_var = tk.StringVar()
        self.preset_label_var = tk.StringVar()
        self.status_var = tk.StringVar(value="就绪")
        self.progress_var = tk.DoubleVar(value=0.0)

        self.engineer_mode_var = tk.BooleanVar(value=False)
        self.log_visible_var = tk.BooleanVar(value=False)
        self.file_list_open_var = tk.BooleanVar(value=False)
        self.results_visible_var = tk.BooleanVar(value=False)
        self.strategy_var = tk.StringVar()
        self.verdict_title_var = tk.StringVar(value="等待开始转换")
        self.verdict_desc_var = tk.StringVar(value="请选择旧机程序与保存位置，点击「开始转换」。")
        self.file_verdict_var = tk.StringVar(value="请在上方清单中点击某一行，查看该程序的中文检验结论。")

        self.inv_vars: dict[str, tk.StringVar] = {
            key: tk.StringVar(value=PREFILL_INV[key]) for key in ("x", "y", "z", "w", "p", "r")
        }
        self.inv_config_var = tk.StringVar(value=PREFILL_INV["config"])
        self.fk_vars: list[tk.StringVar] = [
            tk.StringVar(value=PREFILL_JOINT[i]) for i in range(6)
        ]

    def _configure_window(self) -> None:
        """设置标题、尺寸、主题与全局字体。"""
        self.root.title(WINDOW_TITLE)
        try:  # 状态：按实际 DPI 自适应缩放窗口逻辑尺寸
            dpi_scale = max(1.0, float(self.root.winfo_fpixels("1i")) / 96.0)
        except Exception:  # 状态：DPI 查询失败时回退默认缩放
            dpi_scale = 1.0
        desired_w = int(1020 * dpi_scale)
        desired_h = int(680 * dpi_scale)
        min_w_target = int(860 * dpi_scale)
        min_h_target = int(560 * dpi_scale)
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        if screen_w > 200 and screen_h > 200:  # 状态：屏幕较小时安全钳制初始窗口尺寸
            width = min(desired_w, screen_w - 48)
            height = min(desired_h, screen_h - 68)
            self.root.minsize(min(min_w_target, screen_w - 60), min(min_h_target, screen_h - 80))
            self.root.geometry(f"{width}x{height}")
        else:  # 状态：屏幕尺寸不可用时直接使用缩放后尺寸
            self.root.minsize(min_w_target, min_h_target)
            self.root.geometry(f"{desired_w}x{desired_h}")
        configure_industrial_style(self.root, FONT_UI, FONT_UI_BOLD, FONT_MONO)
        self._icon_photo = apply_window_icon(self.root)
        self.root.option_add("*Font", FONT_UI)

    # ------- 界面搭建 -------

    def _build_ui(self) -> None:
        """构建极简页眉与 Notebook 三个页签。"""
        self.header = MinimalHeader(
            self.root,
            icon_photo=self._icon_photo,
            on_toggle_mode=self._toggle_engineer_mode,
        )
        self.header.pack(side="top", fill="x")

        self.notebook = ttk.Notebook(self.root, style="Shop.TNotebook")
        self.notebook.pack(fill="both", expand=True)
        self.tab_convert = tk.Frame(self.notebook, bg=BG_APP)
        self.tab_point = tk.Frame(self.notebook, bg=BG_APP)
        self.tab_verify = tk.Frame(self.notebook, bg=BG_APP)
        self.notebook.add(self.tab_convert, text="程序转换")
        self.notebook.add(self.tab_point, text="单点正逆解速算")
        self.notebook.add(self.tab_verify, text="模型精度自检")
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self._build_convert_tab()
        self._build_point_tab()
        self._build_verify_tab()

    def _build_convert_tab(self) -> None:
        """按三层渐进式披露搭建转换页：输入行动卡、空态提示与结果区。"""
        self.input_var.trace_add("write", self._on_input_var_changed)
        self.output_var.trace_add("write", self._on_output_var_changed)

        # ------- 第一层：常驻输入与行动卡片 -------
        card = tk.Frame(
            self.tab_convert,
            bg=BG_CARD,
            highlightthickness=1,
            highlightbackground=BORDER_CARD,
        )
        card.pack(fill="x", padx=22, pady=(16, 12))
        inner = tk.Frame(card, bg=BG_CARD)
        inner.pack(fill="x", padx=18, pady=16)

        row1 = tk.Frame(inner, bg=BG_CARD)
        row1.pack(fill="x")
        tk.Label(row1, text="待转换程序", bg=BG_CARD, fg=TEXT_MAIN, font=FONT_UI_BOLD).pack(
            side="left", padx=(0, 8)
        )
        input_entry = ttk.Entry(row1, textvariable=self.input_var)
        input_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        input_entry.bind("<FocusOut>", self._on_input_committed)
        input_entry.bind("<Return>", self._on_input_committed)
        make_action_button(
            row1,
            "选择文件",
            self._choose_input_file,
            kind="secondary",
            font=("Microsoft YaHei UI", 9),
            padx=12,
            pady=4,
        ).pack(side="left", padx=(0, 6))
        make_action_button(
            row1,
            "选择文件夹",
            self._choose_input_dir,
            kind="secondary",
            font=("Microsoft YaHei UI", 9),
            padx=12,
            pady=4,
        ).pack(side="left")

        row2 = tk.Frame(inner, bg=BG_CARD)
        row2.pack(fill="x", pady=(12, 0))
        left = tk.Frame(row2, bg=BG_CARD)
        left.pack(side="left", fill="x", expand=True)
        checks = tk.Frame(left, bg=BG_CARD)
        checks.pack(fill="x", anchor="w")
        ttk.Checkbutton(
            checks,
            text="自动修正超限点",
            variable=self.auto_repair_var,
            command=self._refresh_strategy_text,
            style="Card.TCheckbutton",
        ).pack(side="left", padx=(0, 14))
        ttk.Checkbutton(
            checks,
            text="直接编译 .TP",
            variable=self.emit_tp_var,
            command=self._refresh_strategy_text,
            style="Card.TCheckbutton",
        ).pack(side="left", padx=(0, 14))
        ttk.Checkbutton(
            checks,
            text="包含子文件夹",
            variable=self.recursive_var,
            style="Card.TCheckbutton",
        ).pack(side="left")

        out_row = tk.Frame(left, bg=BG_CARD)
        out_row.pack(fill="x", pady=(8, 0))
        tk.Label(
            out_row,
            textvariable=self.output_hint_var,
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Microsoft YaHei UI", 9),
            anchor="w",
        ).pack(side="left")
        make_action_button(
            out_row,
            "更改...",
            self._choose_output_dir,
            kind="ghost",
            font=("Microsoft YaHei UI", 9),
            padx=6,
            pady=1,
        ).pack(side="left", padx=(6, 0))

        right = tk.Frame(row2, bg=BG_CARD)
        right.pack(side="right", anchor="n", padx=(12, 0))
        self.start_button = make_action_button(
            right,
            "开始转换",
            self._on_start_convert,
            kind="primary",
            font=FONT_UI_BOLD,
            padx=22,
            pady=6,
        )
        self.start_button.pack(side="right")
        self.adv_toggle_btn = make_action_button(
            right,
            "更多设置",
            self._toggle_adv_settings,
            kind="secondary",
            font=("Microsoft YaHei UI", 9),
            padx=12,
            pady=4,
        )
        self.adv_toggle_btn.pack(side="right", padx=(0, 8))

        # ------- 第一点五层：默认折叠的高级设置 -------
        self.adv_frame = tk.Frame(inner, bg="#F8FAFC")
        tk.Frame(self.adv_frame, bg=BORDER_CARD, height=1).pack(fill="x")
        adv_body = tk.Frame(self.adv_frame, bg="#F8FAFC")
        adv_body.pack(fill="x", padx=14, pady=12)

        adv_out_row = tk.Frame(adv_body, bg="#F8FAFC")
        adv_out_row.pack(fill="x", pady=(0, 6))
        tk.Label(adv_out_row, text="输出目录", bg="#F8FAFC", fg=TEXT_MAIN).pack(
            side="left", padx=(0, 8)
        )
        ttk.Entry(adv_out_row, textvariable=self.output_var).pack(
            side="left", fill="x", expand=True
        )

        mode_row = tk.Frame(adv_body, bg="#F8FAFC")
        mode_row.pack(fill="x", pady=4)
        tk.Label(mode_row, text="输出模式", bg="#F8FAFC", fg=TEXT_MAIN).pack(
            side="left", padx=(0, 8)
        )
        ttk.Radiobutton(
            mode_row,
            text="同时输出关节角 LS + 125L 笛卡尔 LS",
            variable=self.mode_var,
            value="both",
            style="Card.TRadiobutton",
        ).pack(side="left", padx=(0, 10))
        ttk.Radiobutton(
            mode_row,
            text="仅关节角 LS",
            variable=self.mode_var,
            value="joint",
            style="Card.TRadiobutton",
        ).pack(side="left", padx=(0, 10))
        ttk.Radiobutton(
            mode_row,
            text="仅 125L 笛卡尔 LS",
            variable=self.mode_var,
            value="cart",
            style="Card.TRadiobutton",
        ).pack(side="left")

        check_row = tk.Frame(adv_body, bg="#F8FAFC")
        check_row.pack(fill="x", pady=4)
        ttk.Checkbutton(
            check_row,
            text="保脉冲减速比换算(210F->125L)",
            variable=self.preserve_pulses_var,
            command=self.update_preset_label,
            style="Subtle.TCheckbutton",
        ).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(
            check_row,
            text="写出 CSV/JSON 报告",
            variable=self.report_var,
            style="Subtle.TCheckbutton",
        ).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(
            check_row,
            text="同步 FILE_NAME",
            variable=self.sync_var,
            style="Subtle.TCheckbutton",
        ).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(
            check_row,
            text="原有关节点也转 125L 笛卡尔",
            variable=self.convert_joint_var,
            style="Subtle.TCheckbutton",
        ).pack(side="left")

        model_row = tk.Frame(adv_body, bg="#F8FAFC")
        model_row.pack(fill="x", pady=4)
        tk.Label(model_row, text="源机型", bg="#F8FAFC", fg=TEXT_MAIN).pack(side="left", padx=(0, 4))
        self.source_model_combo = ttk.Combobox(
            model_row,
            textvariable=self.source_model_var,
            values=list(MODEL_NAMES),
            state="readonly",
            width=9,
        )
        self.source_model_combo.pack(side="left", padx=(0, 12))
        self.source_model_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_preset_label())
        tk.Label(model_row, text="目标机型", bg="#F8FAFC", fg=TEXT_MAIN).pack(side="left", padx=(0, 4))
        self.target_model_combo = ttk.Combobox(
            model_row,
            textvariable=self.target_model_var,
            values=list(MODEL_NAMES),
            state="readonly",
            width=9,
        )
        self.target_model_combo.pack(side="left", padx=(0, 12))
        self.target_model_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_preset_label())
        tk.Label(model_row, text="外部导轨方向", bg="#F8FAFC", fg=TEXT_MAIN).pack(
            side="left", padx=(0, 4)
        )
        self.rail_sign_combo = ttk.Combobox(
            model_row,
            textvariable=self.rail_sign_var,
            values=("+1.0", "-1.0"),
            state="readonly",
            width=6,
        )
        self.rail_sign_combo.pack(side="left", padx=(0, 12))
        tk.Label(
            model_row,
            textvariable=self.preset_label_var,
            bg="#F8FAFC",
            fg=TEXT_MUTED,
            font=FONT_MONO,
        ).pack(side="left")

        override_row = tk.Frame(adv_body, bg="#F8FAFC")
        override_row.pack(fill="x", pady=4)
        tk.Label(override_row, text="连杆覆盖(留空用预设)", bg="#F8FAFC", fg=TEXT_MAIN).pack(
            side="left", padx=(0, 8)
        )
        for label, var in (
            ("源 d4", self.source_d4_var),
            ("源 d6", self.source_d6_var),
            ("目标 d4", self.target_d4_var),
            ("目标 d6", self.target_d6_var),
        ):
            tk.Label(override_row, text=label, bg="#F8FAFC", fg=TEXT_MAIN).pack(
                side="left", padx=(0, 2)
            )
            ttk.Entry(override_row, textvariable=var, width=8).pack(side="left", padx=(0, 10))

        pose_row = tk.Frame(adv_body, bg="#F8FAFC")
        pose_row.pack(fill="x", pady=4)
        tk.Label(pose_row, text="UFRAME", bg="#F8FAFC", fg=TEXT_MAIN).pack(side="left", padx=(0, 2))
        ttk.Entry(pose_row, textvariable=self.uframe_var, width=24).pack(side="left", padx=(0, 10))
        tk.Label(pose_row, text="UTOOL", bg="#F8FAFC", fg=TEXT_MAIN).pack(side="left", padx=(0, 2))
        ttk.Entry(pose_row, textvariable=self.utool_var, width=24).pack(side="left", padx=(0, 10))
        tk.Label(
            pose_row,
            text="格式 X,Y,Z,W,P,R；留空默认全 0",
            bg="#F8FAFC",
            fg=TEXT_MUTED,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left")

        tp_row = tk.Frame(adv_body, bg="#F8FAFC")
        tp_row.pack(fill="x", pady=4)
        tk.Label(tp_row, text="RGX 配置", bg="#F8FAFC", fg=TEXT_MAIN).pack(
            side="left", padx=(0, 8)
        )
        ttk.Entry(tp_row, textvariable=self.rgx_path_var, width=32).pack(
            side="left", padx=(0, 8)
        )
        make_action_button(
            tp_row,
            "浏览...",
            self._choose_rgx_file,
            kind="secondary",
            font=("Microsoft YaHei UI", 9),
            padx=10,
            pady=2,
        ).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(
            tp_row,
            text="TP 严格校验",
            variable=self.tp_strict_var,
            style="Subtle.TCheckbutton",
        ).pack(side="left", padx=(0, 10))
        tk.Label(
            tp_row,
            text="留空使用内置 125L+GP3 配置",
            bg="#F8FAFC",
            fg=TEXT_MUTED,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left")

        tk.Label(
            adv_body,
            textvariable=self.strategy_var,
            bg="#F8FAFC",
            fg=TEXT_MUTED,
            font=("Microsoft YaHei UI", 9),
            anchor="w",
            justify="left",
        ).pack(fill="x", pady=(6, 0))

        self.mode_var.trace_add("write", lambda *_a: self._refresh_strategy_text())
        self.report_var.trace_add("write", lambda *_a: self._refresh_strategy_text())
        self.emit_tp_var.trace_add("write", lambda *_a: self._refresh_strategy_text())

        # ------- 临时进度行：仅转换期间出现 -------
        self.progress_frame = tk.Frame(inner, bg=BG_CARD)
        self.progress_bar = SlimProgressBar(self.progress_frame, self.progress_var, height=6)
        self.progress_bar.pack(side="left", fill="x", expand=True)
        self.rounded_progress = self.progress_bar
        tk.Label(
            self.progress_frame,
            textvariable=self.status_var,
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Microsoft YaHei UI", 9),
            anchor="e",
        ).pack(side="right", padx=(10, 0))

        # ------- 空态提示：首次转换前仅显示一句平静提示 -------
        self.empty_hint_frame = tk.Frame(self.tab_convert, bg=BG_APP)
        tk.Label(
            self.empty_hint_frame,
            text="选择 .LS 文件或文件夹后，点击「开始转换」",
            bg=BG_APP,
            fg=TEXT_MUTED,
            font=("Microsoft YaHei UI", 10),
        ).pack(expand=True)

        # ------- 第二层：转换后的精简结果区 -------
        self.results_pane = ttk.PanedWindow(self.tab_convert, orient="vertical")
        self.result_card = tk.Frame(
            self.results_pane,
            bg=BG_CARD,
            highlightthickness=1,
            highlightbackground=BORDER_CARD,
        )
        self._table_card = self.result_card
        self.results_pane.add(self.result_card, weight=3)

        self.verdict_box = tk.Frame(
            self.result_card,
            bg=GREEN_BG,
            highlightthickness=1,
            highlightbackground=GREEN_BORDER,
        )
        self.verdict_box.pack(fill="x", padx=16, pady=(14, 10))
        self.verdict_emblem = StatusEmblem(self.verdict_box, size=26)
        self.verdict_emblem.pack(side="left", padx=(12, 10), pady=10)

        verdict_text_col = tk.Frame(self.verdict_box, bg=GREEN_BG)
        verdict_text_col.pack(side="left", fill="x", expand=True, pady=10)
        self._verdict_title_label = tk.Label(
            verdict_text_col,
            textvariable=self.verdict_title_var,
            bg=GREEN_BG,
            fg=TEXT_MAIN,
            font=("Microsoft YaHei UI", 11, "bold"),
            anchor="w",
        )
        self._verdict_title_label.pack(fill="x")
        self._verdict_desc_label = tk.Label(
            verdict_text_col,
            textvariable=self.verdict_desc_var,
            bg=GREEN_BG,
            fg=TEXT_MUTED,
            font=("Microsoft YaHei UI", 9),
            anchor="w",
            justify="left",
        )
        self._verdict_desc_label.pack(fill="x")

        verdict_actions = tk.Frame(self.verdict_box, bg=GREEN_BG)
        verdict_actions.pack(side="right", padx=(8, 12), pady=10)
        self.open_dir_button = make_action_button(
            verdict_actions,
            "打开输出文件夹",
            self._open_output_dir,
            kind="primary",
            font=("Microsoft YaHei UI", 9),
            padx=14,
            pady=5,
        )
        self.open_dir_button.configure(state="disabled")
        self.open_dir_button.pack(side="left", padx=(0, 8))
        self.open_csv_button = make_action_button(
            verdict_actions,
            "CSV 报告",
            self._open_csv_report,
            kind="secondary",
            font=("Microsoft YaHei UI", 9),
            padx=12,
            pady=5,
        )
        self.open_csv_button.configure(state="disabled")
        self.open_csv_button.pack(side="left")
        self._verdict_bg_widgets = (
            verdict_text_col,
            self._verdict_title_label,
            self._verdict_desc_label,
            verdict_actions,
        )

        self.disclosure_bar = tk.Frame(self.result_card, bg=BG_CARD)
        self.disclosure_bar.pack(fill="x", padx=14, pady=(2, 8))
        self.toggle_list_btn = make_action_button(
            self.disclosure_bar,
            "查看文件清单 (0)",
            self._toggle_file_list,
            kind="ghost",
            font=("Microsoft YaHei UI", 9),
            padx=8,
            pady=3,
        )
        self.toggle_list_btn.pack(side="left")

        self.filter_bar = tk.Frame(self.disclosure_bar, bg=BG_CARD)
        filter_defs = (
            ("all", "全部"),
            ("fail", "仅看失败"),
            ("warn", "仅看需留意"),
            ("ok", "仅看通过"),
        )
        for key, text in filter_defs:
            btn = make_action_button(
                self.filter_bar,
                text,
                lambda k=key: self._on_filter_click(k),
                kind="secondary",
                font=("Microsoft YaHei UI", 9),
                padx=8,
                pady=2,
            )
            btn.pack(side="left", padx=(0, 4))
            self._filter_buttons[key] = btn

        self.toggle_log_btn = make_action_button(
            self.disclosure_bar,
            "查看技术日志",
            self._toggle_log_drawer,
            kind="ghost",
            font=("Microsoft YaHei UI", 9),
            padx=8,
            pady=3,
        )
        self.toggle_log_btn.pack(side="right")

        # ------- 第二层乙：可折叠文件清单 -------
        self.table_body = tk.Frame(self.result_card, bg=BG_CARD)
        tree_frame = tk.Frame(self.table_body, bg=BG_CARD)
        tree_frame.pack(fill="both", expand=True, padx=14, pady=(4, 4))
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            tree_frame, columns=TREE_COLUMNS, show="headings", selectmode="browse", height=2
        )
        for col, heading, width, anchor in TREE_HEADINGS:
            self.tree.heading(col, text=heading)
            self.tree.column(col, width=width, anchor=anchor, stretch=True)
        self.tree.configure(displaycolumns=SHOP_DISPLAY_COLUMNS)
        self.tree.tag_configure("row_ok_even", background="#FFFFFF", foreground=TEXT_MAIN)
        self.tree.tag_configure("row_ok_odd", background="#F8FAFC", foreground=TEXT_MAIN)
        self.tree.tag_configure("row_warn", background="#FFFBEB", foreground="#92400E")
        self.tree.tag_configure("row_fail", background="#FEF2F2", foreground="#991B1B")
        y_scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self._x_scroll = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=self._x_scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        if bool(self.engineer_mode_var.get()):  # 状态：仅工程师模式显示横向滚动条
            self._x_scroll.grid(row=1, column=0, sticky="ew")
        else:
            self._x_scroll.grid_remove()
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        self.file_verdict_frame = tk.Frame(
            self.table_body,
            bg=BLUE_BG,
            highlightthickness=1,
            highlightbackground=BLUE_BORDER,
        )
        self.file_verdict_frame.pack(fill="x", padx=14, pady=(0, 12))
        self.file_verdict_label = tk.Label(
            self.file_verdict_frame,
            textvariable=self.file_verdict_var,
            bg=BLUE_BG,
            fg=TEXT_MAIN,
            font=("Microsoft YaHei UI", 9),
            anchor="w",
            justify="left",
            wraplength=900,
        )
        self.file_verdict_label.pack(side="left", fill="x", expand=True, padx=10, pady=6)

        # ------- 第三层：可折叠技术日志抽屉 -------
        self.detail_pane = tk.Frame(self.results_pane, bg=BG_TERM)
        log_header = tk.Frame(self.detail_pane, bg="#1E293B")
        log_header.pack(fill="x")
        tk.Label(
            log_header,
            text="技术日志（供工程师核查关节角、IK/回代误差与原始告警）",
            bg="#1E293B",
            fg="#E2E8F0",
            font=("Microsoft YaHei UI", 9, "bold"),
            anchor="w",
        ).pack(side="left", padx=10, pady=6)
        for text, command in (
            ("收起日志", self._toggle_log_drawer),
            ("导出 .log", self._export_logs),
            ("复制全部日志", self._copy_detail_logs),
            ("显示汇总日志", self._show_summary_log),
        ):
            make_action_button(
                log_header,
                text,
                command,
                kind="dark",
                font=("Microsoft YaHei UI", 8, "bold"),
                padx=8,
                pady=2,
            ).pack(side="right", padx=(0, 6), pady=4)
        self.detail_text = scrolledtext.ScrolledText(
            self.detail_pane, height=4, font=FONT_MONO, wrap="word"
        )
        self.detail_text.pack(fill="both", expand=True)
        self._init_text_tags(self.detail_text)
        self._sync_results_visibility()

    def _build_point_tab(self) -> None:
        """页签二：左栏逆解转 125L，右栏正解对比。"""
        self.tab_point.columnconfigure(0, weight=1)
        self.tab_point.columnconfigure(1, weight=1)
        self.tab_point.rowconfigure(0, weight=1)

        left = tk.Frame(
            self.tab_point,
            bg=BG_CARD,
            highlightthickness=1,
            highlightbackground=BORDER_CARD,
        )
        left.grid(row=0, column=0, sticky="nsew", padx=(22, 6), pady=16)
        left.columnconfigure(1, weight=1)
        left.columnconfigure(3, weight=1)
        tk.Label(
            left,
            text="笛卡尔 -> 关节角 & 125L",
            bg=BG_CARD,
            fg=TEXT_MAIN,
            font=FONT_UI_BOLD,
            anchor="w",
        ).grid(row=0, column=0, columnspan=4, sticky="ew", padx=18, pady=(16, 8))
        inv_labels = (("X", "x"), ("Y", "y"), ("Z", "z"), ("W", "w"), ("P", "p"), ("R", "r"))
        for idx, (label, key) in enumerate(inv_labels):
            row = 1 + idx // 2
            col = (idx % 2) * 2
            tk.Label(left, text=label, bg=BG_CARD, fg=TEXT_MAIN).grid(
                row=row, column=col, sticky="e", padx=(12, 2), pady=4
            )
            ttk.Entry(left, textvariable=self.inv_vars[key], width=14).grid(
                row=row, column=col + 1, sticky="w", padx=(0, 10), pady=4
            )
        tk.Label(left, text="CONFIG", bg=BG_CARD, fg=TEXT_MAIN).grid(
            row=4, column=0, sticky="e", padx=(12, 2), pady=4
        )
        ttk.Entry(left, textvariable=self.inv_config_var).grid(
            row=4, column=1, columnspan=3, sticky="ew", padx=(0, 10), pady=4
        )
        make_action_button(
            left,
            "逆解并转 125L",
            self._on_inverse_click,
            kind="primary",
            font=FONT_UI_BOLD,
        ).grid(row=5, column=0, columnspan=4, sticky="ew", padx=14, pady=(8, 6))
        left.rowconfigure(6, weight=1)
        self.inv_text = scrolledtext.ScrolledText(left, height=16, font=FONT_MONO, wrap="word")
        self.inv_text.grid(row=6, column=0, columnspan=4, sticky="nsew", padx=14, pady=(0, 6))
        self._init_text_tags(self.inv_text)
        make_action_button(left, "复制结果", self._copy_inverse_result, padx=10, pady=3).grid(
            row=7, column=0, columnspan=4, sticky="e", padx=14, pady=(0, 12)
        )

        right = tk.Frame(
            self.tab_point,
            bg=BG_CARD,
            highlightthickness=1,
            highlightbackground=BORDER_CARD,
        )
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 22), pady=16)
        right.columnconfigure(1, weight=1)
        right.columnconfigure(3, weight=1)
        tk.Label(
            right,
            text="关节角 -> 210F & 125L 正解对比",
            bg=BG_CARD,
            fg=TEXT_MAIN,
            font=FONT_UI_BOLD,
            anchor="w",
        ).grid(row=0, column=0, columnspan=4, sticky="ew", padx=18, pady=(16, 8))
        for idx, var in enumerate(self.fk_vars):
            row = 1 + idx // 2
            col = (idx % 2) * 2
            tk.Label(right, text=f"J{idx + 1}", bg=BG_CARD, fg=TEXT_MAIN).grid(
                row=row, column=col, sticky="e", padx=(12, 2), pady=4
            )
            ttk.Entry(right, textvariable=var, width=14).grid(
                row=row, column=col + 1, sticky="w", padx=(0, 10), pady=4
            )
        make_action_button(
            right,
            "计算正解对比",
            self._on_forward_click,
            kind="primary",
            font=FONT_UI_BOLD,
        ).grid(row=4, column=0, columnspan=4, sticky="ew", padx=14, pady=(8, 6))
        right.rowconfigure(5, weight=1)
        self.fk_text = scrolledtext.ScrolledText(right, height=16, font=FONT_MONO, wrap="word")
        self.fk_text.grid(row=5, column=0, columnspan=4, sticky="nsew", padx=14, pady=(0, 14))
        self._init_text_tags(self.fk_text)

    def _build_verify_tab(self) -> None:
        """页签三：基准点精度自检。"""
        top = tk.Frame(self.tab_verify, bg=BG_APP)
        top.pack(fill="x", padx=22, pady=(16, 8))
        make_action_button(
            top,
            "运行精度自检",
            self._on_verify_click,
            kind="primary",
            font=FONT_UI_BOLD,
        ).pack(side="left", padx=(0, 10))
        tk.Label(
            top,
            text="校验 12 组 210F 实测点、4 组 125L 仿真点与 8 组新真机 125L 实测点，切换本页首次自动运行",
            bg=BG_APP,
            fg=TEXT_MUTED,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left")
        self.verify_text = scrolledtext.ScrolledText(self.tab_verify, font=FONT_MONO, wrap="none")
        self.verify_text.pack(fill="both", expand=True, padx=22, pady=(0, 16))
        self._init_text_tags(self.verify_text)

    # ------- 文本控件辅助 -------

    @staticmethod
    def _init_text_tags(widget: tk.Text) -> None:
        """为日志文本控件设置暗色终端主题并注册 ok/warn/err 配色标签。"""
        widget.configure(
            bg=BG_TERM,
            fg=FG_TERM,
            insertbackground="#F5B800",
            relief="flat",
            padx=10,
            pady=8,
        )
        widget.tag_configure("ok", foreground="#86EFAC")
        widget.tag_configure("warn", foreground="#FBBF24")
        widget.tag_configure("err", foreground="#F87171")

    @staticmethod
    def _write_text(widget: tk.Text, lines: list[tuple[str, str]]) -> None:
        """以只读模式整体刷新文本控件内容。"""
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        for tag, text in lines:
            widget.insert("end", text + "\n", tag)
        widget.configure(state="disabled")

    def _show_detail(self, lines: list[tuple[str, str]]) -> None:
        """刷新页签一的明细框。"""
        self._write_text(self.detail_text, lines)

    # ------- 模式切换与折叠抽屉 -------

    def _sync_results_visibility(self) -> None:
        """同步结果区与空态提示的显隐。"""
        show_results = bool(self._has_results) or bool(self.engineer_mode_var.get())
        if show_results:
            self.results_visible_var.set(True)
            if self.empty_hint_frame.winfo_manager():
                self.empty_hint_frame.pack_forget()
            if not self.results_pane.winfo_manager():
                self.results_pane.pack(fill="both", expand=True, padx=22, pady=(0, 12))
        else:
            self.results_visible_var.set(False)
            if self.results_pane.winfo_manager():
                self.results_pane.pack_forget()
            if not self.empty_hint_frame.winfo_manager():
                self.empty_hint_frame.pack(fill="both", expand=True, padx=22, pady=(0, 12))
        self._refresh_results_pane_fill()

    def _refresh_results_pane_fill(self) -> None:
        """表格与技术日志均折叠时让结果卡片紧贴内容高度。"""
        if self.results_pane.winfo_manager():
            expand_needed = bool(self.file_list_open_var.get()) or bool(self.log_visible_var.get())
            self.results_pane.pack_configure(
                fill="both" if expand_needed else "x", expand=expand_needed
            )

    def _toggle_engineer_mode(self) -> None:
        """切换现场简洁模式与工程师诊断模式。"""
        enabled = not bool(self.engineer_mode_var.get())
        self.engineer_mode_var.set(enabled)
        self._apply_mode()

    def _apply_mode(self) -> None:
        """按当前模式显示或隐藏高级页签、误差列与技术日志抽屉。"""
        enabled = bool(self.engineer_mode_var.get())
        try:  # 状态：现场模式隐藏单页签栏，工程师模式恢复标准页签
            self.notebook.configure(style="TNotebook" if enabled else "Shop.TNotebook")
        except tk.TclError:
            pass
        if enabled:  # 状态：工程师模式恢复全部页签与误差列
            for tab, text in ((self.tab_point, "单点正逆解速算"), (self.tab_verify, "模型精度自检")):
                try:
                    self.notebook.add(tab, text=text)
                except tk.TclError:  # 状态：页签已存在时忽略重复添加
                    pass
                try:
                    self.notebook.tab(tab, state="normal")
                except tk.TclError:  # 状态：旧版 Tk 不支持页签状态时忽略
                    pass
            self.tree.configure(displaycolumns=TREE_COLUMNS)
            if hasattr(self, "_x_scroll"):
                self._x_scroll.grid()
            self._set_log_visible(True)
        else:  # 状态：现场模式仅保留转换页签与关键列
            self._set_log_visible(bool(self._log_user_override) and bool(self.log_visible_var.get()))
            try:
                if self.notebook.select() in (str(self.tab_point), str(self.tab_verify)):
                    self.notebook.select(self.tab_convert)
                self.notebook.hide(self.tab_point)
                self.notebook.hide(self.tab_verify)
            except tk.TclError:  # 状态：页签已隐藏时忽略
                pass
            self.tree.configure(displaycolumns=SHOP_DISPLAY_COLUMNS)
            if hasattr(self, "_x_scroll"):
                self._x_scroll.grid_remove()
            if not self._log_user_override:
                self._set_log_visible(False)
        self.header.set_engineer_mode(enabled)
        self._sync_results_visibility()

    def _set_log_visible(self, visible: bool) -> None:
        """添加或移除底部技术日志抽屉。"""
        self.log_visible_var.set(bool(visible))
        if visible:
            if not self._log_added:
                try:
                    self.results_pane.add(self.detail_pane, weight=3)
                    self._log_added = True
                    try:
                        self.results_pane.pane(self.result_card, weight=3)
                    except Exception:  # 状态：旧版 Tk 不支持修改窗格权重时忽略
                        pass
                except tk.TclError:  # 状态：重复添加时忽略
                    self._log_added = False
                self._schedule_sash_position()
        else:
            if self._log_added:
                try:
                    self.results_pane.forget(self.detail_pane)
                except tk.TclError:  # 状态：已移除时忽略
                    pass
                self._log_added = False
        if hasattr(self, "toggle_log_btn"):  # 状态：同步按钮文案
            self.toggle_log_btn.configure(text="收起技术日志" if visible else "查看技术日志")
        self._refresh_results_pane_fill()

    def _schedule_sash_position(self) -> None:
        """窗口空闲时把上下窗格分隔条定位到约 48% 处。"""
        def _place_sash() -> None:
            try:
                self.results_pane.update_idletasks()
                total = self.results_pane.winfo_height()
                if total > 160:
                    self.results_pane.sashpos(0, int(total * 0.55))
            except Exception:  # 状态：窗格未布局或 sash 不可用时忽略
                pass

        try:
            self.root.after_idle(_place_sash)
            self.root.after(20, _place_sash)
        except Exception:  # 状态：主循环未就绪时忽略
            pass

    def _toggle_log_drawer(self) -> None:
        """用户主动展开或折叠技术日志抽屉。"""
        self._log_user_override = True
        self._set_log_visible(not bool(self.log_visible_var.get()))

    def _toggle_adv_settings(self) -> None:
        """展开或折叠高级参数设置区。"""
        self._adv_open = not self._adv_open
        if self._adv_open:
            pady = (12, 0)
            if self.progress_frame.winfo_manager():
                self.adv_frame.pack(fill="x", pady=pady, before=self.progress_frame)
            else:
                self.adv_frame.pack(fill="x", pady=pady)
            self.adv_toggle_btn.configure(text="收起设置")
        else:
            self.adv_frame.pack_forget()
            self.adv_toggle_btn.configure(text="更多设置")

    def _show_progress_frame(self) -> None:
        """转换开始时在行动卡片内显示进度行。"""
        if not self.progress_frame.winfo_manager():
            if self.adv_frame.winfo_manager():
                self.progress_frame.pack(fill="x", pady=(12, 0), after=self.adv_frame)
            else:
                self.progress_frame.pack(fill="x", pady=(12, 0))

    def _hide_progress_frame(self) -> None:
        """转换结束时收起进度行。"""
        if self.progress_frame.winfo_manager():
            self.progress_frame.pack_forget()

    def _show_summary_log(self) -> None:
        """恢复显示最近一次批量转换汇总日志。"""
        lines = self._batch_summary_lines or [
            ("ok", "等待转换：请选择输入路径与输出目录后点击「开始转换」。")
        ]
        self._show_detail(lines)

    def _copy_detail_logs(self) -> None:
        """复制技术日志框内全部文本到剪贴板。"""
        text = self.detail_text.get("1.0", "end-1c")
        self.root.clipboard_clear()
        self.root.clipboard_append(text)

    def _export_logs(self) -> None:
        """把当前技术日志导出为 .log 文本文件。"""
        target = filedialog.asksaveasfilename(
            title="导出技术日志",
            defaultextension=".log",
            filetypes=[("日志文件", "*.log"), ("所有文件", "*.*")],
        )
        if not target:  # 状态：取消导出不改动文件
            return
        try:
            Path(target).write_text(self.detail_text.get("1.0", "end-1c"), encoding="utf-8")
        except OSError as exc:  # 状态：写入失败弹窗提示
            messagebox.showerror("导出失败", str(exc))

    # ------- 输入联动与策略摘要 -------

    def _on_input_var_changed(self, *_args: object) -> None:
        """输入路径变化时保持界面状态同步。"""
        if self._converting:  # 状态：转换中不打断流程提示
            return

    def _on_output_var_changed(self, *_args: object) -> None:
        """输出路径变化时刷新顶部轻量输出位置提示。"""
        raw = self.output_var.get().strip()
        if not raw:
            self.output_hint_var.set(OUTPUT_HINT_DEFAULT)
            return
        short_path = raw if len(raw) <= 56 else "..." + raw[-53:]
        self.output_hint_var.set("输出位置：" + short_path)

    def _refresh_strategy_text(self) -> None:
        """刷新高级设置底部的转换策略摘要文字。"""
        src_name = self.source_model_var.get().strip() or "210F"
        dst_name = self.target_model_var.get().strip() or "125L"
        pulse_text = "保脉冲换算开启" if self.preserve_pulses_var.get() else "保脉冲换算关闭"
        mode_map = {"both": "同时输出两种 LS", "joint": "仅输出关节角 LS", "cart": "仅输出 125L 笛卡尔 LS"}
        mode_text = mode_map.get(self.mode_var.get(), "同时输出两种 LS")
        report_text = "自动输出汇总表" if self.report_var.get() else "不输出汇总表"
        repair_text = (
            "自动调整超限点(L1/L2)开启" if self.auto_repair_var.get() else "自动调整超限点关闭"
        )
        tp_text = "直接编译 .TP 开启" if self.emit_tp_var.get() else "直接编译 .TP 关闭"
        self.strategy_var.set(
            f"当前转换策略：{src_name} >> {dst_name}  |  {pulse_text}  |  {mode_text}"
            f"  |  {report_text}  |  {repair_text}  |  {tp_text}"
        )

    # ------- 路径选择与预填 -------

    def prefill_input(self, path: str) -> None:
        """选择或拖放得到输入路径后同步推导默认输出目录。"""
        raw = str(path).strip().strip('"')
        if not raw:  # 状态：空路径不处理
            return
        self.input_var.set(raw)
        derived = _derive_default_output(raw)
        if derived is not None:  # 状态：自动填充推导出的输出目录
            self._auto_output = str(derived)
            self.output_var.set(str(derived))

    def _on_input_committed(self, _event: object = None) -> None:
        """手工输入或粘贴路径后，仅在输出为空或仍为自动值时刷新默认输出。"""
        derived = _derive_default_output(self.input_var.get())
        if derived is None:  # 状态：输入为空直接返回
            return
        current = self.output_var.get().strip()
        if not current or current == (self._auto_output or ""):  # 状态：不覆盖手工指定的输出目录
            self._auto_output = str(derived)
            self.output_var.set(str(derived))

    def _dialog_initial_dir(self) -> str:
        """为文件对话框选取当前已填目录作为起点。"""
        for raw in (self.input_var.get(), self.output_var.get()):
            text = raw.strip().strip('"')
            if not text:
                continue
            path = Path(text)
            if path.is_dir():  # 状态：命中已存在目录
                return str(path)
            if path.parent.is_dir():  # 状态：取父目录作为起点
                return str(path.parent)
        return str(Path.cwd())

    def _choose_input_file(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 .LS 文件",
            filetypes=[("FANUC LS 程序", "*.LS *.ls"), ("所有文件", "*.*")],
            initialdir=self._dialog_initial_dir(),
        )
        if path:  # 状态：取消选择不改动界面
            self.prefill_input(path)

    def _choose_input_dir(self) -> None:
        path = filedialog.askdirectory(title="选择程序目录", initialdir=self._dialog_initial_dir())
        if path:  # 状态：取消选择不改动界面
            self.prefill_input(path)

    def _choose_output_dir(self) -> None:
        path = filedialog.askdirectory(title="选择输出目录", initialdir=self._dialog_initial_dir())
        if path:  # 状态：手工指定输出后不再自动覆盖
            self._auto_output = None
            self.output_var.set(path)

    def _choose_rgx_file(self) -> None:
        """选择 .rgx 站点配置文件。"""
        path = filedialog.askopenfilename(
            title="选择 RGX 配置",
            filetypes=[("RGX 配置", "*.rgx"), ("所有文件", "*.*")],
            initialdir=self._dialog_initial_dir(),
        )
        if path:  # 状态：取消选择不改动界面
            self.rgx_path_var.set(path)

    # ------- 设置与同步构建 ConvertOptions -------

    def update_preset_label(self) -> None:
        """刷新机型预设连杆值显示与策略摘要。"""
        src_name = self.source_model_var.get().strip() or "210F"
        dst_name = self.target_model_var.get().strip() or "125L"
        self._refresh_strategy_text()
        try:
            src_model = get_model(src_name)
            dst_model = get_model(dst_name)
        except KinematicsError:  # 状态：未知机型显示提示
            self.preset_label_var.set("预设: 未知机型")
            return
        pulse_text = "开启" if self.preserve_pulses_var.get() else "关闭"
        self.preset_label_var.set(
            f"预设 d4/d6: 源 {src_model.name} {src_model.d4_mm:.0f}/{src_model.d6_mm:.0f}"
            f" | 目标 {dst_model.name} {dst_model.d4_mm:.0f}/{dst_model.d6_mm:.0f}"
            f" | 保脉冲: {pulse_text}"
        )

    def build_convert_options(self) -> ConvertOptions:
        """从界面表单同步构建 ConvertOptions，非法输入抛出 ValueError。"""
        source_model = self.source_model_var.get().strip() or "210F"
        target_model = self.target_model_var.get().strip() or "125L"
        try:
            get_model(source_model)  # 状态：提前校验机型名称合法
            get_model(target_model)
        except KinematicsError as exc:
            raise ValueError(str(exc)) from exc
        try:
            rail_sign = float(self.rail_sign_var.get() or 1.0)
        except ValueError as exc:
            raise ValueError(f"外部导轨方向必须是数字: {self.rail_sign_var.get()!r}") from exc
        return ConvertOptions(
            source_model=source_model,
            target_model=target_model,
            source_d4_mm=_parse_optional_float(self.source_d4_var.get(), "源 d4"),
            source_d6_mm=_parse_optional_float(self.source_d6_var.get(), "源 d6"),
            target_d4_mm=_parse_optional_float(self.target_d4_var.get(), "目标 d4"),
            target_d6_mm=_parse_optional_float(self.target_d6_var.get(), "目标 d6"),
            uframe_xyzwpr=_parse_optional_pose(self.uframe_var.get(), "UFRAME"),
            utool_xyzwpr=_parse_optional_pose(self.utool_var.get(), "UTOOL"),
            convert_existing_joint_in_target=bool(self.convert_joint_var.get()),
            preserve_pulses=bool(self.preserve_pulses_var.get()),
            auto_repair_limits=bool(self.auto_repair_var.get()),
            rail_axis_sign=rail_sign,
            sync_filename=bool(self.sync_var.get()),
        )

    # ------- 转换流程 -------

    def _clear_results(self) -> None:
        """清空结果表格与选中映射。"""
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._records.clear()

    def _on_start_convert(self) -> None:
        """校验表单并在后台线程启动转换。"""
        if self._converting:  # 状态：转换中忽略重复点击
            return
        input_raw = self.input_var.get().strip().strip('"')
        if not input_raw:  # 状态：缺少输入路径直接提示
            messagebox.showwarning("缺少输入路径", "请选择 .LS 文件或程序目录")
            return
        src_path = Path(input_raw)
        if not src_path.exists():  # 状态：输入不存在直接提示
            messagebox.showerror("输入路径不存在", str(src_path))
            return
        output_raw = self.output_var.get().strip().strip('"')
        if not output_raw:  # 状态：输出为空时自动推导默认目录
            derived = _derive_default_output(input_raw)
            if derived is not None:
                output_raw = str(derived)
                self._auto_output = output_raw
                self.output_var.set(output_raw)
        if not output_raw:
            messagebox.showwarning("缺少输出目录", "请选择输出目录")
            return
        try:
            options = self.build_convert_options()
        except ValueError as exc:  # 状态：表单参数非法直接提示
            messagebox.showerror("参数错误", str(exc))
            return

        mode = self.mode_var.get()
        emit_joint = mode in ("both", "joint")
        emit_target = mode in ("both", "cart")
        recursive = bool(self.recursive_var.get())
        write_report = bool(self.report_var.get())
        emit_tp = bool(self.emit_tp_var.get())
        rgx_raw = self.rgx_path_var.get().strip().strip('"')
        rgx_path = Path(rgx_raw) if rgx_raw else None
        tp_strict = bool(self.tp_strict_var.get())
        if emit_tp and rgx_path is not None and not rgx_path.is_file():  # 状态：指定的 RGX 必须存在
            messagebox.showerror("RGX 文件不存在", str(rgx_path))
            return
        out_dir = Path(output_raw)

        self._converting = True
        self.start_button.configure(state="disabled")
        self.open_dir_button.configure(state="disabled")
        self.open_csv_button.configure(state="disabled")
        self.progress_var.set(0.0)
        self.progress_bar.set_tone("running")
        self.status_var.set("正在准备转换...")
        self._show_progress_frame()
        self._clear_results()
        self._has_results = False
        self._sync_results_visibility()
        self._show_detail([("ok", f"开始转换: {src_path} -> {out_dir}")])
        worker = threading.Thread(
            target=self._convert_worker,
            args=(
                src_path,
                out_dir,
                options,
                emit_joint,
                emit_target,
                recursive,
                write_report,
                emit_tp,
                rgx_path,
                tp_strict,
            ),
            daemon=True,
        )
        worker.start()

    def _convert_worker(
        self,
        src_path: Path,
        out_dir: Path,
        options: ConvertOptions,
        emit_joint: bool,
        emit_target: bool,
        recursive: bool,
        write_report: bool,
        emit_tp: bool = False,
        rgx_path: Path | None = None,
        tp_strict: bool = False,
    ) -> None:
        """后台线程跑转换，禁止直接触碰 Tk 控件，全部经 root.after 回主线程。"""
        try:
            report = convert_path(
                src_path,
                out_dir,
                options,
                emit_joint=emit_joint,
                emit_target=emit_target,
                recursive=recursive,
                write_report=write_report,
                emit_tp=emit_tp,
                rgx_path=rgx_path,
                tp_strict=tp_strict,
                progress_callback=self._worker_progress,
            )
        except Exception as exc:  # 状态：异常回传主线程提示
            self.root.after(0, self._finish_error, str(exc))
            return
        self.root.after(0, self._finish_success, report)

    def _worker_progress(self, done: int, total: int, name: str) -> None:
        """后台线程的进度回调，转投主线程刷新。"""
        self.root.after(0, self._apply_progress, done, total, name)

    def _apply_progress(self, done: int, total: int, name: str) -> None:
        """主线程刷新进度条与状态文字。"""
        percent = 0.0 if total <= 0 else done * 100.0 / total
        self.progress_var.set(percent)
        self.status_var.set(f"[{done}/{total}] {name}")

    def _finish_success(self, report: BatchConversionReport) -> None:
        """主线程回填转换结果。"""
        self._converting = False
        self._last_report = report
        self.start_button.configure(state="normal")
        self.progress_var.set(100.0)
        self._hide_progress_frame()
        self._populate_report(report)
        failed_total = report.total_failed + report.total_errors
        self.status_var.set(
            f"完成: 文件 {report.total_files}, 点数 {report.total_points}, 失败 {failed_total}"
        )
        self.open_dir_button.configure(state="normal")
        if report.report_csv is not None:  # 状态：仅有报告时才启用打开报告按钮
            self.open_csv_button.configure(state="normal")
        else:
            self.open_csv_button.configure(state="disabled")

    def _finish_error(self, message: str) -> None:
        """主线程提示转换失败。"""
        self._converting = False
        self.start_button.configure(state="normal")
        self.progress_var.set(0.0)
        self.progress_bar.set_tone("fail")
        self._hide_progress_frame()
        self.status_var.set("转换失败")
        self._show_detail([("err", f"转换失败: {message}")])
        messagebox.showerror("转换失败", message)

    def _row_counts(self) -> tuple[int, int, int, int]:
        """统计通过、需留意、失败与总文件数。"""
        pass_files = sum(1 for _rec, key, _values in self._all_rows if key == "ok")
        warn_files = sum(1 for _rec, key, _values in self._all_rows if key == "warn")
        fail_files = sum(1 for _rec, key, _values in self._all_rows if key == "fail")
        return pass_files, warn_files, fail_files, len(self._all_rows)

    def _populate_report(self, report: BatchConversionReport) -> None:
        """填充文件汇总表、精简结论横幅与默认汇总日志。"""
        self._clear_results()
        self._all_rows = []
        for rec in report.files:
            res = rec.result
            if res.failed_count > 0 or res.errors:  # 状态：存在失败点标红状态
                status = "失败"
                key = "fail"
            elif rec.tp_error:  # 状态：TP 编译失败标红状态
                status = "TP编译失败"
                key = "fail"
            elif res.risk_high_count > 0:  # 状态：无失败但含高风险点标黄状态
                status = "含高风险"
                key = "warn"
            elif res.repaired_l1_count + res.repaired_l2_count + res.wjnt_patched_count > 0:  # 状态：已自动修正标黄状态
                status = "已自动修正"
                key = "warn"
            elif res.warnings or rec.tp_warnings:  # 状态：仅告警标黄状态
                status = "需留意"
                key = "warn"
            else:
                status = "通过"
                key = "ok"
            values = (
                rec.relative_path,
                res.prog_name,
                res.point_count,
                res.converted_count,
                res.kept_count,
                res.failed_count,
                f"{res.max_ik_pos_err_mm:.4f}",
                f"{res.max_roundtrip_joint_err_deg:.4f}",
                len(res.warnings),
                status,
            )
            self._all_rows.append((rec, key, values))

        self._active_filter = "all"
        self._apply_filter("all")
        self._update_dashboard(report)
        self._has_results = True
        self._sync_results_visibility()

        pass_files, warn_files, fail_files, _total = self._row_counts()
        repaired_total = report.total_repaired_l1 + report.total_repaired_l2
        # 状态：完全无失败无告警无修正时保持文件清单折叠，否则自动展开
        if (
            fail_files == 0
            and warn_files == 0
            and repaired_total == 0
            and report.total_risk_high == 0
            and report.total_wjnt_patched == 0
            and not bool(self.engineer_mode_var.get())
        ):
            self._set_file_list_open(False)
        else:
            self._set_file_list_open(True)

        lines: list[tuple[str, str]] = [
            ("ok", "=== 本次转换汇总 ==="),
            ("ok", f"输入路径: {report.input_path}"),
            ("ok", f"输出目录: {report.output_dir}"),
            ("ok", f"目标机型: {report.target_model}"),
            ("ok", f"保脉冲换算: {'开启' if report.preserve_pulses else '关闭'}"),
            ("ok", f"超限自动调整: {'开启' if report.auto_repair_limits else '关闭'}"),
            (
                "ok",
                f"自动调整点数: L1 无损 {report.total_repaired_l1} | L2 微调 {report.total_repaired_l2}",
            ),
            ("ok", f"WJNT 奇异点修复: {report.total_wjnt_patched} 行"),
            (
                "warn" if report.total_risk_high > 0 else "ok",
                f"风险分级点数(腕部/扫描球): 高风险 {report.total_risk_high} | "
                f"中风险 {report.total_risk_medium} | 低风险 {report.total_risk_low}",
            ),
            ("ok", f"处理文件数: {report.total_files} | 跳过日志数: {len(report.skipped_files)}"),
            (
                "ok",
                f"点位总数: {report.total_points} | 已转换 {report.total_converted} | "
                f"保留 {report.total_kept} | 失败 {report.total_failed}",
            ),
            (
                "ok",
                f"最大 IK 误差: {report.max_ik_pos_err_mm:.6f} mm / "
                f"{report.max_ik_rot_err_deg:.6f} deg | 最大回代: {report.max_roundtrip_joint_err_deg:.6f} deg",
            ),
            ("ok", f"告警条数: {report.total_warnings} | 错误条数: {report.total_errors}"),
        ]
        if report.emit_tp:  # 状态：开启 TP 编译时追加编译统计
            tp_tag = "err" if report.total_tp_failed > 0 else "ok"
            lines.append(
                (
                    tp_tag,
                    f"TP 编译: 成功 {report.total_tp_compiled} 份 | 失败 {report.total_tp_failed} 份",
                )
            )
        if report.total_risk_high > 0:  # 状态：逐文件输出高风险点号列表供现场核对
            for rec in report.files:
                if rec.result.high_risk_points:
                    lines.append(
                        (
                            "warn",
                            f"  高风险点 [{rec.relative_path}]: "
                            + ", ".join(f"P[{i}]" for i in rec.result.high_risk_points),
                        )
                    )
        if report.report_json is not None:  # 状态：报告路径存在才显示
            lines.append(("ok", f"JSON 报告: {report.report_json}"))
        if report.report_csv is not None:
            lines.append(("ok", f"CSV 报告: {report.report_csv}"))
        if report.skipped_files:  # 状态：列出跳过的非 TP 日志
            lines.append(("warn", "--- 跳过日志列表 ---"))
            for item in report.skipped_files:
                lines.append(("warn", f"  {item}"))
        has_tp_warnings = any(rec.tp_warnings for rec in report.files)
        has_tp_errors = any(rec.tp_error for rec in report.files)
        if report.total_warnings > 0 or has_tp_warnings:  # 状态：汇总全部告警明细
            lines.append(("warn", "--- 告警明细 ---"))
            for rec in report.files:
                for msg in rec.result.warnings:
                    lines.append(("warn", f"  [{rec.relative_path}] {msg}"))
                for msg in rec.tp_warnings:
                    lines.append(("warn", f"  [{rec.relative_path}] TP: {msg}"))
        else:
            lines.append(("ok", "无告警"))
        if report.total_errors > 0 or has_tp_errors:  # 状态：汇总全部错误明细
            lines.append(("err", "--- 错误明细 ---"))
            for rec in report.files:
                for msg in rec.result.errors:
                    lines.append(("err", f"  [{rec.relative_path}] {msg}"))
                if rec.tp_error:
                    lines.append(("err", f"  [{rec.relative_path}] TP: {rec.tp_error}"))
        else:
            lines.append(("ok", "无错误"))
        self._batch_summary_lines = lines
        self._show_detail(lines)

    def _update_dashboard(self, report: BatchConversionReport) -> None:
        """刷新中文结论横幅配色与文案。"""
        pass_files, warn_files, fail_files, total_files = self._row_counts()
        repaired_total = report.total_repaired_l1 + report.total_repaired_l2
        tp_note = ""
        if report.emit_tp and report.total_tp_compiled > 0:  # 状态：说明已同步编译生成 TP
            tp_note = f"已同步编译生成 {report.total_tp_compiled} 份 .TP 文件。"
        self._update_filter_button_texts()

        if total_files == 0:  # 状态：未发现可转换文件
            state = "warn"
            bg, border = AMBER_BG, AMBER_BORDER
            self.verdict_title_var.set("未发现可转换程序")
            self.verdict_desc_var.set("目录内没有可处理的 .LS 程序，请确认输入路径与子文件夹选项。")
            self.progress_bar.set_tone("warn")
        elif fail_files > 0:  # 状态：存在失败程序禁止上机
            state = "fail"
            bg, border = RED_BG, RED_BORDER
            if report.emit_tp and report.total_tp_failed > 0:  # 状态：含 TP 编译失败时明确提示
                self.verdict_title_var.set(
                    f"转换未全部通过：{fail_files} 份程序存在失败点位或 TP 编译失败，禁止拷贝上机"
                )
            else:
                self.verdict_title_var.set(
                    f"转换未全部通过：{fail_files} 份程序存在失败点位，禁止拷贝上机"
                )
            self.verdict_desc_var.set(
                f"共处理 {total_files} 份程序（通过 {pass_files} 份，需留意 {warn_files} 份，"
                f"失败 {fail_files} 份），请勿直接上机。"
            )
            self.progress_bar.set_tone("fail")
        elif warn_files > 0 or repaired_total > 0 or report.total_wjnt_patched > 0:  # 状态：含告警、自动修正或 WJNT 补丁需提示低速确认
            state = "warn"
            bg, border = AMBER_BG, AMBER_BORDER
            if report.total_risk_high > 0:  # 状态：存在高风险点醒目提示 T1 贴身确认
                self.verdict_title_var.set(
                    f"全部 {total_files} 份程序已生成（含 {report.total_risk_high} 个高风险点，请 T1 贴身确认）"
                )
                desc = (
                    f"高风险 {report.total_risk_high} / 中风险 {report.total_risk_medium} / "
                    f"低风险 {report.total_risk_low}，自动修正 L1 {report.total_repaired_l1} / "
                    f"L2 {report.total_repaired_l2}"
                )
                if report.total_wjnt_patched > 0:
                    desc += f" / WJNT {report.total_wjnt_patched} 处"
                desc += "；请低速确认腕部与扫描球间隙后再上机。"
                desc += tp_note
                self.verdict_desc_var.set(desc)
            elif repaired_total > 0:
                self.verdict_title_var.set(
                    f"全部 {total_files} 份程序已生成（已自动修正 {repaired_total} 个超限点）"
                )
                desc = (
                    f"其中无损调整 {report.total_repaired_l1} 点、姿态微调 "
                    f"{report.total_repaired_l2} 点"
                )
                if report.total_wjnt_patched > 0:
                    desc += f"，WJNT 避奇异 {report.total_wjnt_patched} 处"
                desc += "，建议首次上机调低倍率确认轨迹。"
                desc += tp_note
                self.verdict_desc_var.set(desc)
            elif report.total_wjnt_patched > 0:  # 状态：仅 WJNT 补丁时说明避奇异处理
                self.verdict_title_var.set(
                    f"全部 {total_files} 份程序已生成（已自动补 WJNT 避奇异 {report.total_wjnt_patched} 处）"
                )
                self.verdict_desc_var.set(
                    "程序无错误，L 段近奇异处已自动追加 WJNT 避免 SRVO-114，建议首次上机调低倍率确认。"
                    + tp_note
                )
            else:
                self.verdict_title_var.set(
                    f"全部 {total_files} 份程序已生成（含 {warn_files} 份提醒）"
                )
                self.verdict_desc_var.set(
                    "程序无错误，部分点位含限位或指令提醒，建议首次上机调低倍率确认。" + tp_note
                )
            self.progress_bar.set_tone("warn")
        else:  # 状态：全部通过可直接上机
            state = "pass"
            bg, border = GREEN_BG, GREEN_BORDER
            self.verdict_title_var.set(
                f"转换全部成功（共 {total_files} 份程序 / {report.total_points} 个点位）"
            )
            self.verdict_desc_var.set(
                "所有点位均通过运动学校验且无异常提醒，可直接拷贝至机器人使用。" + tp_note
            )
            self.progress_bar.set_tone("pass")

        self.verdict_box.configure(bg=bg, highlightbackground=border)
        for widget in self._verdict_bg_widgets:
            widget.configure(bg=bg)
        self.verdict_emblem.set_state(state, bg)

    def _update_filter_button_texts(self) -> None:
        """依据当前结果刷新筛选按钮上的数量。"""
        counts = {"all": len(self._all_rows), "fail": 0, "warn": 0, "ok": 0}
        for _rec, key, _values in self._all_rows:
            counts[key] = counts.get(key, 0) + 1
        labels = {"all": "全部", "fail": "仅看失败", "warn": "仅看需留意", "ok": "仅看通过"}
        for key, button in self._filter_buttons.items():
            button.configure(text=f"{labels[key]} ({counts.get(key, 0)})")
        if hasattr(self, "toggle_list_btn"):
            count = len(self._all_rows)
            if bool(self.file_list_open_var.get()):
                self.toggle_list_btn.configure(text=f"收起文件清单 ({count})")
            else:
                self.toggle_list_btn.configure(text=f"查看文件清单 ({count})")

    def _on_filter_click(self, key: str) -> None:
        """切换结果清单的快速筛选条件。"""
        self._active_filter = key
        self._apply_filter(key)

    def _apply_filter(self, key: str) -> None:
        """按筛选条件重绘结果表格，保留全部行数据与记录映射。"""
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._records.clear()
        row_index = 0
        for rec, row_key, values in self._all_rows:
            if key != "all" and row_key != key:  # 状态：按筛选条件跳过不匹配行
                continue
            if row_key == "fail":
                tag = "row_fail"
            elif row_key == "warn":
                tag = "row_warn"
            else:
                tag = "row_ok_even" if row_index % 2 == 0 else "row_ok_odd"
            iid = self.tree.insert("", "end", values=values, tags=(tag,))
            self._records[iid] = rec
            row_index += 1
        for btn_key, button in self._filter_buttons.items():
            if btn_key == key:
                button.configure(bg=BLUE, fg="#FFFFFF")
                setattr(button, "_base_bg", BLUE)
                setattr(button, "_hover_bg", BLUE_HOVER)
            else:
                button.configure(bg="#F1F5F9", fg="#334155")
                setattr(button, "_base_bg", "#F1F5F9")
                setattr(button, "_hover_bg", "#E2E8F0")
        self._update_filter_button_texts()

    def _toggle_file_list(self) -> None:
        """展开或收起文件清单。"""
        self._set_file_list_open(not bool(self.file_list_open_var.get()))

    def _set_file_list_open(self, open_state: bool) -> None:
        """控制文件清单与筛选条的显隐。"""
        open_state = bool(open_state)
        self.file_list_open_var.set(open_state)
        if open_state:
            if not self.table_body.winfo_manager():
                self.table_body.pack(fill="both", expand=True)
            if not self.filter_bar.winfo_manager():
                self.filter_bar.pack(side="left", padx=(8, 0))
        else:
            if self.table_body.winfo_manager():
                self.table_body.pack_forget()
            if self.filter_bar.winfo_manager():
                self.filter_bar.pack_forget()
        if hasattr(self, "toggle_list_btn"):
            count = len(self._all_rows)
            self.toggle_list_btn.configure(
                text=f"收起文件清单 ({count})" if open_state else f"查看文件清单 ({count})"
            )
        self._refresh_results_pane_fill()

    def _on_tree_select(self, _event: object = None) -> None:
        """点击表格行时展示对应文件的告警/错误/前 40 点摘要与中文结论。"""
        selection = self.tree.selection()
        if not selection:  # 状态：无选中项不刷新
            return
        rec = self._records.get(selection[0])
        if rec is None:  # 状态：非结果行忽略
            return
        self._show_detail(self._file_detail_lines(rec))
        self._update_file_verdict(rec)

    def _update_file_verdict(self, rec: FileConversionRecord) -> None:
        """在表格下方以无术语中文展示当前文件的检验结论。"""
        res = rec.result
        if res.failed_count > 0 or res.errors:  # 状态：存在失败点为红色警告
            bg, border, fg = RED_BG, RED_BORDER, "#991B1B"
            text = (
                f"{rec.relative_path}：该程序转换未通过（失败点位 {res.failed_count} 个），禁止拷贝上机；"
                "请联系工程师展开技术日志排查。"
            )
        elif rec.tp_error:  # 状态：TP 编译失败标红禁止上机
            bg, border, fg = RED_BG, RED_BORDER, "#991B1B"
            text = (
                f"{rec.relative_path}：TP 编译失败（{rec.tp_error}），禁止拷贝上机；"
                "请联系工程师核查后再处理。"
            )
        elif res.risk_high_count > 0:  # 状态：无失败但含高风险点用琥珀色醒目提示
            bg, border, fg = AMBER_BG, AMBER_BORDER, "#92400E"
            shown = list(res.high_risk_points[:8])
            point_text = ", ".join(f"P[{i}]" for i in shown)
            if len(res.high_risk_points) > 8:  # 状态：超过 8 个仅列前 8 个并写总数
                point_text += f" 等共 {res.risk_high_count} 个"
            text = (
                f"{rec.relative_path}：程序已生成，但含 {res.risk_high_count} 个高风险点（{point_text}），"
                f"含 {len(res.warnings)} 条提醒，请 T1 低速确认腕部与扫描球间隙后再上机。"
            )
        elif res.repaired_l1_count + res.repaired_l2_count + res.wjnt_patched_count > 0:  # 状态：超限点或 WJNT 已自动修正需提示低速试运行
            repaired = res.repaired_l1_count + res.repaired_l2_count
            if res.warnings:  # 状态：调整后仍有提醒用琥珀色
                bg, border, fg = AMBER_BG, AMBER_BORDER, "#92400E"
            else:
                bg, border, fg = GREEN_BG, GREEN_BORDER, "#166534"
            text = (
                f"{rec.relative_path}：程序已生成，已自动调整 {repaired} 个超限点"
                f"（L1 无损 {res.repaired_l1_count} / L2 微调 {res.repaired_l2_count}），"
                f"WJNT 避奇异 {res.wjnt_patched_count} 处，中风险 {res.risk_medium_count} / "
                f"低风险 {res.risk_low_count}，含 {len(res.warnings)} 条提醒，"
                "建议先低速试运行确认后再上机。"
            )
        elif res.warnings:  # 状态：仅告警为琥珀色提醒
            bg, border, fg = AMBER_BG, AMBER_BORDER, "#92400E"
            text = (
                f"{rec.relative_path}：程序已生成，但含 {len(res.warnings)} 条提醒（可能涉及软限位或指令），"
                "建议先低速试运行确认后再上机。"
            )
        else:  # 状态：全部正常为绿色通过
            bg, border, fg = GREEN_BG, GREEN_BORDER, "#166534"
            text = (
                f"{rec.relative_path}：检验通过（共 {res.point_count} 个点位，全部正常），可直接拷贝到机器人使用。"
            )
            if rec.tp_out:  # 状态：已编译 TP 时补充说明
                text += f" 已编译 .TP：{rec.tp_out}"
        self.file_verdict_frame.configure(bg=bg, highlightbackground=border)
        self.file_verdict_label.configure(bg=bg, fg=fg)
        self.file_verdict_var.set(text)

    @staticmethod
    def _file_detail_lines(rec: FileConversionRecord) -> list[tuple[str, str]]:
        """构造单文件明细文本行。"""
        res = rec.result
        newline_text = "CRLF" if res.newline == "\r\n" else "LF"
        lines: list[tuple[str, str]] = [
            ("ok", f"=== 文件 {rec.relative_path} ==="),
            ("ok", f"程序名: {res.prog_name} | 编码: {res.encoding} | 换行: {newline_text}"),
            (
                "ok",
                f"点数 {res.point_count} | 已转换 {res.converted_count} | "
                f"保留 {res.kept_count} | 失败 {res.failed_count}",
            ),
            (
                "ok",
                f"最大 IK 误差 {res.max_ik_pos_err_mm:.6f} mm / {res.max_ik_rot_err_deg:.6f} deg | "
                f"最大回代 {res.max_roundtrip_joint_err_deg:.6f} deg",
            ),
            (
                "ok",
                f"自动调整: L1 无损 {res.repaired_l1_count} | L2 微调 {res.repaired_l2_count}",
            ),
            ("ok", f"WJNT 奇异点修复: {res.wjnt_patched_count} 行"),
            (
                "warn" if res.risk_high_count > 0 else "ok",
                f"风险分级(腕部/扫描球): 高风险 {res.risk_high_count} | "
                f"中风险 {res.risk_medium_count} | 低风险 {res.risk_low_count}",
            ),
            ("ok", f"关节版输出: {rec.joint_out or '未写出'}"),
            ("ok", f"125L 笛卡尔输出: {rec.target_out or '未写出'}"),
            ("ok", f"TP 输出: {rec.tp_out or '未写出'}"),
        ]
        if res.warnings:  # 状态：逐条列出告警
            lines.append(("warn", f"告警 {len(res.warnings)} 条:"))
            for msg in res.warnings:
                lines.append(("warn", f"  {msg}"))
        else:
            lines.append(("ok", "无告警"))
        if res.errors:  # 状态：逐条列出错误
            lines.append(("err", f"错误 {len(res.errors)} 条:"))
            for msg in res.errors:
                lines.append(("err", f"  {msg}"))
        else:
            lines.append(("ok", "无错误"))
        if rec.tp_warnings:  # 状态：逐条列出 TP 编译告警
            lines.append(("warn", f"TP 编译告警 {len(rec.tp_warnings)} 条:"))
            for msg in rec.tp_warnings:
                lines.append(("warn", f"  {msg}"))
        if rec.tp_error:  # 状态：展示 TP 编译错误
            lines.append(("err", f"TP 编译错误: {rec.tp_error}"))
        if res.high_risk_points:  # 状态：列出高风险点号清单供核对
            lines.append(
                (
                    "warn",
                    "高风险点号清单: " + ", ".join(f"P[{i}]" for i in res.high_risk_points),
                )
            )
        lines.append(("ok", "--- 前 40 个点位关节角 / 125L 坐标对照 ---"))
        for point in res.points[:40]:  # 状态：仅展示前 40 个点防止卡顿
            lines.append(("ok", _point_summary_line(point)))
        if len(res.points) > 40:
            lines.append(("ok", f"... 其余 {len(res.points) - 40} 个点见 JSON/CSV 报告"))
        return lines

    def _open_path(self, path_text: str | None, label: str) -> None:
        """用系统默认方式打开文件或目录，Windows 使用 os.startfile。"""
        if not path_text:  # 状态：无路径给出提示
            messagebox.showinfo(label, "路径为空")
            return
        path = Path(path_text)
        if not path.exists():  # 状态：路径不存在给出提示
            messagebox.showwarning(label, f"路径不存在: {path}")
            return
        try:
            if hasattr(os, "startfile"):  # 状态：Windows 原生打开
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                messagebox.showinfo(label, str(path))
        except OSError as exc:  # 状态：打开失败提示原因
            messagebox.showerror(label, f"无法打开: {exc}")

    def _open_output_dir(self) -> None:
        target = self._last_report.output_dir if self._last_report is not None else self.output_var.get()
        self._open_path(target, "打开输出文件夹")

    def _open_csv_report(self) -> None:
        csv_path = self._last_report.report_csv if self._last_report is not None else None
        self._open_path(csv_path, "CSV 报告")

    # ------- 页签二：单点计算 -------

    def calculate_cartesian_to_joint(self) -> dict[str, object]:
        """读取左栏表单执行 210F 逆解并生成 125L 位姿与真机格式文本块。"""
        xyz = _parse_floats(", ".join(self.inv_vars[k].get() for k in ("x", "y", "z")), 3, "X/Y/Z")
        wpr = _parse_floats(", ".join(self.inv_vars[k].get() for k in ("w", "p", "r")), 3, "W/P/R")
        config_text = self.inv_config_var.get().strip()
        if not config_text:  # 状态：CONFIG 缺失直接报错
            raise ValueError("CONFIG 不能为空")
        try:
            FanucConfig.parse(config_text)  # 状态：提前校验配置串格式
        except KinematicsError as exc:
            raise ValueError(str(exc)) from exc
        preserve = bool(self.preserve_pulses_var.get())
        result = convert_cartesian_pose(
            xyz, wpr, config_text, get_model("210F"), get_model("125L"),
            preserve_pulses=preserve,
        )
        j = result.joints_deg
        src_j = result.source_joints_deg
        tx, ty, tz = result.target_xyz_mm
        tw, tp, tr = result.target_wpr_deg
        tcfg = result.target_config.format()
        joint_block = format_gp1_joint(0, 0, j, newline="\n")
        cart_block = format_gp1_cartesian(0, 0, result.target_xyz_mm, result.target_wpr_deg, tcfg, newline="\n")

        lines: list[tuple[str, str]] = [
            ("ok", "=== 笛卡尔 -> 关节角(210F) & 125L ==="),
            (
                "ok",
                f"输入位姿: X={xyz[0]:.3f} Y={xyz[1]:.3f} Z={xyz[2]:.3f} "
                f"W={wpr[0]:.3f} P={wpr[1]:.3f} R={wpr[2]:.3f}",
            ),
            ("ok", f"输入 CONFIG: {config_text}"),
        ]
        if preserve:  # 状态：保脉冲开启时分别展示源与目标关节角
            lines.extend([
                ("ok", "--- 源机型 210F 关节角 ---"),
                ("ok", f"J1={src_j[0]:.3f}  J2={src_j[1]:.3f}  J3={src_j[2]:.3f}"),
                ("ok", f"J4={src_j[3]:.3f}  J5={src_j[4]:.3f}  J6={src_j[5]:.3f}"),
                ("ok", "--- 目标机型 125L 保脉冲关节角 ---"),
                ("ok", f"J1={j[0]:.3f}  J2={j[1]:.3f}  J3={j[2]:.3f}"),
                ("ok", f"J4={j[3]:.3f}  J5={j[4]:.3f}  J6={j[5]:.3f}"),
            ])
        else:
            lines.extend([
                ("ok", f"关节角(同关节角模式): J1={j[0]:.3f}  J2={j[1]:.3f}  J3={j[2]:.3f}"),
                ("ok", f"J4={j[3]:.3f}  J5={j[4]:.3f}  J6={j[5]:.3f}"),
            ])
        lines.extend([
            ("ok", f"125L XYZ: X={tx:.3f} Y={ty:.3f} Z={tz:.3f}"),
            ("ok", f"125L WPR: W={tw:.3f} P={tp:.3f} R={tr:.3f}"),
            ("ok", f"125L CONFIG: {tcfg}"),
            ("ok", f"IK 误差: {result.ik_pos_err_mm:.6f} mm / {result.ik_rot_err_deg:.6f} deg"),
            ("ok", f"回代关节误差: {result.roundtrip_joint_err_deg:.6f} deg"),
        ])
        if result.config_changed:  # 状态：配置串变化给出提醒
            lines.append(("warn", f"配置串已变化: {result.source_config.format()} -> {tcfg}"))
        if result.singular:  # 状态：腕部奇异给出提醒
            lines.append(("warn", "腕部奇异点: J5 接近 0 或 180 度"))
        for warn in result.limit_warnings:
            lines.append(("warn", f"软限位告警: {warn}"))
        lines.append(("ok", "--- 真机格式关节块 ---"))
        lines.append(("ok", joint_block.rstrip("\n")))
        lines.append(("ok", "--- 真机格式 125L 笛卡尔块 ---"))
        lines.append(("ok", cart_block.rstrip("\n")))
        self._last_inverse_text = "\n".join(text for _, text in lines)
        self._write_text(self.inv_text, lines)
        return {
            "joints_deg": result.joints_deg,
            "source_joints_deg": result.source_joints_deg,
            "pulses_preserved": result.pulses_preserved,
            "target_xyz_mm": result.target_xyz_mm,
            "target_wpr_deg": result.target_wpr_deg,
            "target_config": tcfg,
            "ik_pos_err_mm": result.ik_pos_err_mm,
            "ik_rot_err_deg": result.ik_rot_err_deg,
            "roundtrip_joint_err_deg": result.roundtrip_joint_err_deg,
            "config_changed": result.config_changed,
            "joint_block": joint_block,
            "cartesian_block": cart_block,
            "text": self._last_inverse_text,
        }

    def calculate_forward_compare(self) -> dict[str, object]:
        """读取右栏 J1..J6 并排输出 210F 与 125L 正解及三轴差值。"""
        joints = _parse_floats(", ".join(var.get() for var in self.fk_vars), 6, "J1..J6")
        fk_210 = forward_kinematics(joints, get_model("210F"))
        fk_125 = forward_kinematics(joints, get_model("125L"))
        dx = fk_125.xyz_mm[0] - fk_210.xyz_mm[0]
        dy = fk_125.xyz_mm[1] - fk_210.xyz_mm[1]
        dz = fk_125.xyz_mm[2] - fk_210.xyz_mm[2]
        dist = (dx * dx + dy * dy + dz * dz) ** 0.5
        lines: list[tuple[str, str]] = [
            ("ok", "=== 关节角正解对比 ==="),
            ("ok", "输入关节: " + ", ".join(f"J{i + 1}={joints[i]:.3f}" for i in range(6))),
            (
                "ok",
                "210F: X={:.3f} Y={:.3f} Z={:.3f} W={:.3f} P={:.3f} R={:.3f} CFG={}".format(
                    *fk_210.xyz_mm, *fk_210.wpr_deg, fk_210.config.format()
                ),
            ),
            (
                "ok",
                "125L: X={:.3f} Y={:.3f} Z={:.3f} W={:.3f} P={:.3f} R={:.3f} CFG={}".format(
                    *fk_125.xyz_mm, *fk_125.wpr_deg, fk_125.config.format()
                ),
            ),
            ("ok", f"差值: ΔX={dx:.3f} ΔY={dy:.3f} ΔZ={dz:.3f} |Δ|={dist:.3f} mm"),
        ]
        self._write_text(self.fk_text, lines)
        return {
            "fk_210f_xyz": fk_210.xyz_mm,
            "fk_210f_wpr": fk_210.wpr_deg,
            "fk_210f_config": fk_210.config.format(),
            "fk_125l_xyz": fk_125.xyz_mm,
            "fk_125l_wpr": fk_125.wpr_deg,
            "fk_125l_config": fk_125.config.format(),
            "delta_xyz": (dx, dy, dz),
            "delta_norm": dist,
        }

    def _on_inverse_click(self) -> None:
        try:
            self.calculate_cartesian_to_joint()
        except Exception as exc:  # 状态：计算异常弹窗提示
            messagebox.showerror("计算失败", str(exc))

    def _on_forward_click(self) -> None:
        try:
            self.calculate_forward_compare()
        except Exception as exc:  # 状态：计算异常弹窗提示
            messagebox.showerror("计算失败", str(exc))

    def _copy_inverse_result(self) -> None:
        """把最近一次逆解结果复制到剪贴板。"""
        if not self._last_inverse_text:  # 状态：尚无结果时不覆盖剪贴板
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self._last_inverse_text)

    # ------- 页签三：精度自检 -------

    def run_precision_selfcheck(self) -> str:
        """运行基准点精度自检并刷新页签三文本框。"""
        summary = verify_benchmark()
        report_text = summary.format_report()
        self._selftest_ran = True
        self._write_text(self.verify_text, [("ok", report_text)])
        return report_text

    def _on_verify_click(self) -> None:
        try:
            self.run_precision_selfcheck()
        except Exception as exc:  # 状态：自检异常弹窗提示
            messagebox.showerror("精度自检失败", str(exc))

    def _on_tab_changed(self, _event: object = None) -> None:
        """切到精度自检页签首次自动运行。"""
        if self.notebook.select() == str(self.tab_verify) and not self._selftest_ran:  # 状态：仅首次自动触发
            self._on_verify_click()

    # ------- 窗口销毁 -------

    def destroy(self) -> None:
        """销毁主窗口。"""
        self.root.destroy()


# ------- 自检与入口 -------


def _run_self_test(args: list[str]) -> int:
    """静默执行 GUI 自检：基准点、单点计算与可选转换器链路。"""
    index = args.index("--self-test")
    positional = [item for item in args[index + 1:] if not item.startswith("-")]
    input_arg = Path(positional[0]) if len(positional) >= 1 else None
    out_arg = Path(positional[1]) if len(positional) >= 2 else None

    root = tk.Tk()
    root.withdraw()
    try:
        app = ConverterApp(root)
        report_text = app.run_precision_selfcheck()
        if "210F" not in report_text or "125L" not in report_text:  # 状态：自检文本不完整视为失败
            raise RuntimeError("精度自检输出异常")
        inverse = app.calculate_cartesian_to_joint()
        source_joints = inverse["source_joints_deg"]
        expected = (-111.239, 26.073, -40.921, -69.138, -23.560, 28.632)
        if max(abs(a - b) for a, b in zip(source_joints, expected)) > 0.01:  # 状态：源逆解偏离实测点
            raise RuntimeError("单点逆解源关节角与示例实测点不符")
        if inverse["ik_pos_err_mm"] > 0.01 or inverse["ik_rot_err_deg"] > 0.01:
            raise RuntimeError("单点逆解误差超限")
        forward = app.calculate_forward_compare()
        if forward["delta_norm"] <= 0.0:  # 状态：两机型正解不应完全重合
            raise RuntimeError("210F 与 125L 正解对比异常")
        if input_arg is not None:  # 状态：可选跑一次真实转换链路
            if not input_arg.exists():
                raise FileNotFoundError(f"自检输入路径不存在: {input_arg}")
            out_dir = out_arg if out_arg is not None else _derive_default_output(str(input_arg))
            if out_dir is None:
                raise RuntimeError("无法推导自检输出目录")
            events: list[tuple[int, int, str]] = []
            options = app.build_convert_options()
            report = convert_path(
                input_arg,
                out_dir,
                options,
                emit_tp=True,
                progress_callback=lambda done, total, name: events.append((done, total, name)),
            )
            if not report.files:  # 状态：转换结果为空视为失败
                raise RuntimeError("转换结果为空")
            if report.total_tp_compiled < 1:  # 状态：自检必须编出至少一份 TP
                raise RuntimeError("TP 编译结果为空")
            if report.total_tp_failed != 0:  # 状态：自检不允许 TP 编译失败
                raise RuntimeError("TP 编译失败")
            if not events:  # 状态：进度回调未触发视为失败
                raise RuntimeError("进度回调未触发")
    except Exception as exc:  # 状态：自检失败输出诊断并返回非零
        print(f"GUI_SELF_TEST_FAILED: {exc}", file=sys.stderr)
        return 1
    finally:
        root.destroy()
    print("GUI_SELF_TEST_OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    """GUI 主入口，支持 --self-test 自检与拖放路径参数预填。"""
    args = list(sys.argv[1:] if argv is None else argv)
    enable_windows_dpi_awareness()
    if "--self-test" in args:  # 状态：自检模式不进入消息循环
        return _run_self_test(args)
    root = tk.Tk()
    app = ConverterApp(root)
    positional = [item for item in args if not item.startswith("-")]
    if positional:  # 状态：拖放到 exe 图标的路径自动预填
        app.prefill_input(positional[0])
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
