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
WINDOW_GEOMETRY = "1080x740"
WINDOW_MIN_SIZE = (920, 640)
MODEL_NAMES = ("210F", "125L", "165F", "210F_IC")

FONT_UI = ("Microsoft YaHei UI", 10)
FONT_UI_BOLD = ("Microsoft YaHei UI", 10, "bold")
FONT_MONO = ("Consolas", 10)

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
    return line


# ------- 主窗口 -------


class ConverterApp:
    """tkinter 主界面：转换、单点速算与精度自检三个页签。"""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self._converting = False
        self._auto_output: str | None = None
        self._records: dict[str, FileConversionRecord] = {}
        self._last_report: BatchConversionReport | None = None
        self._last_inverse_text = ""
        self._selftest_ran = False

        self._init_vars()
        self._configure_window()
        self._build_ui()
        self.update_preset_label()
        self._write_text(self.detail_text, [("ok", "等待转换：请选择输入路径与输出目录后点击「开始转换」。")])

    # ------- 变量与窗口初始化 -------

    def _init_vars(self) -> None:
        """集中创建所有 StringVar/BooleanVar/DoubleVar。"""
        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.mode_var = tk.StringVar(value="both")
        self.recursive_var = tk.BooleanVar(value=False)
        self.sync_var = tk.BooleanVar(value=False)
        self.convert_joint_var = tk.BooleanVar(value=False)
        self.preserve_pulses_var = tk.BooleanVar(value=True)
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
        self.root.geometry(WINDOW_GEOMETRY)
        self.root.minsize(*WINDOW_MIN_SIZE)
        style = ttk.Style(self.root)
        themes = style.theme_names()
        if "vista" in themes:  # 状态：Win 原生主题优先
            style.theme_use("vista")
        elif "clam" in themes:  # 状态：无 vista 时回退 clam
            style.theme_use("clam")
        self.root.option_add("*Font", FONT_UI)
        style.configure(".", font=FONT_UI)
        style.configure("Treeview", font=FONT_UI, rowheight=26)
        style.configure("Treeview.Heading", font=FONT_UI_BOLD)
        style.configure("Hint.TLabel", foreground="#666666")
        style.configure("Mono.TLabel", font=FONT_MONO)
        style.configure("Primary.TButton", font=FONT_UI_BOLD)

    # ------- 界面搭建 -------

    def _build_ui(self) -> None:
        """构建 Notebook 三个页签。"""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=8)
        self.tab_convert = ttk.Frame(self.notebook)
        self.tab_point = ttk.Frame(self.notebook)
        self.tab_verify = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_convert, text="LS 批量/单文件转换")
        self.notebook.add(self.tab_point, text="单点正逆解速算")
        self.notebook.add(self.tab_verify, text="模型精度自检")
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self._build_convert_tab()
        self._build_point_tab()
        self._build_verify_tab()

    def _build_convert_tab(self) -> None:
        """页签一：输入输出、转换设置、操作进度与结果区。"""
        io_frame = ttk.LabelFrame(self.tab_convert, text="输入与输出")
        io_frame.pack(fill="x", padx=8, pady=(8, 4))
        io_frame.columnconfigure(1, weight=1)
        ttk.Label(io_frame, text="输入路径").grid(row=0, column=0, sticky="w", padx=(8, 4), pady=4)
        input_entry = ttk.Entry(io_frame, textvariable=self.input_var)
        input_entry.grid(row=0, column=1, sticky="ew", pady=4)
        input_entry.bind("<FocusOut>", self._on_input_committed)
        input_entry.bind("<Return>", self._on_input_committed)
        ttk.Button(io_frame, text="选择 .LS 文件", command=self._choose_input_file).grid(
            row=0, column=2, padx=(6, 4), pady=4
        )
        ttk.Button(io_frame, text="选择程序目录", command=self._choose_input_dir).grid(
            row=0, column=3, padx=(0, 8), pady=4
        )
        ttk.Label(io_frame, text="输出目录").grid(row=1, column=0, sticky="w", padx=(8, 4), pady=4)
        ttk.Entry(io_frame, textvariable=self.output_var).grid(row=1, column=1, sticky="ew", pady=4)
        ttk.Button(io_frame, text="选择输出目录", command=self._choose_output_dir).grid(
            row=1, column=2, columnspan=2, sticky="w", padx=(6, 8), pady=4
        )

        settings = ttk.LabelFrame(self.tab_convert, text="转换设置")
        settings.pack(fill="x", padx=8, pady=4)
        mode_row = ttk.Frame(settings)
        mode_row.pack(fill="x", padx=8, pady=(6, 2))
        ttk.Label(mode_row, text="输出模式").pack(side="left", padx=(0, 8))
        ttk.Radiobutton(mode_row, text="同时输出关节角 LS + 125L 笛卡尔 LS", variable=self.mode_var, value="both").pack(
            side="left", padx=(0, 10)
        )
        ttk.Radiobutton(mode_row, text="仅关节角 LS", variable=self.mode_var, value="joint").pack(
            side="left", padx=(0, 10)
        )
        ttk.Radiobutton(mode_row, text="仅 125L 笛卡尔 LS", variable=self.mode_var, value="cart").pack(side="left")

        check_row = ttk.Frame(settings)
        check_row.pack(fill="x", padx=8, pady=2)
        ttk.Checkbutton(check_row, text="递归子目录", variable=self.recursive_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(check_row, text="同步 FILE_NAME", variable=self.sync_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(
            check_row, text="原有关节点也转 125L 笛卡尔", variable=self.convert_joint_var
        ).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(
            check_row, text="保脉冲减速比换算(210F→125L)", variable=self.preserve_pulses_var,
            command=self.update_preset_label,
        ).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(check_row, text="写出 CSV/JSON 报告", variable=self.report_var).pack(side="left")

        model_row = ttk.Frame(settings)
        model_row.pack(fill="x", padx=8, pady=2)
        ttk.Label(model_row, text="源机型").pack(side="left", padx=(0, 4))
        self.source_model_combo = ttk.Combobox(
            model_row, textvariable=self.source_model_var, values=list(MODEL_NAMES),
            state="readonly", width=10,
        )
        self.source_model_combo.pack(side="left", padx=(0, 12))
        self.source_model_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_preset_label())
        ttk.Label(model_row, text="目标机型").pack(side="left", padx=(0, 4))
        self.target_model_combo = ttk.Combobox(
            model_row, textvariable=self.target_model_var, values=list(MODEL_NAMES),
            state="readonly", width=10,
        )
        self.target_model_combo.pack(side="left", padx=(0, 12))
        self.target_model_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_preset_label())
        ttk.Label(model_row, textvariable=self.preset_label_var, style="Mono.TLabel").pack(side="left")

        override_row = ttk.Frame(settings)
        override_row.pack(fill="x", padx=8, pady=2)
        ttk.Label(override_row, text="连杆覆盖(留空用预设)").pack(side="left", padx=(0, 8))
        for label, var in (
            ("源 d4", self.source_d4_var),
            ("源 d6", self.source_d6_var),
            ("目标 d4", self.target_d4_var),
            ("目标 d6", self.target_d6_var),
        ):
            ttk.Label(override_row, text=label).pack(side="left", padx=(0, 2))
            ttk.Entry(override_row, textvariable=var, width=8).pack(side="left", padx=(0, 10))

        pose_row = ttk.Frame(settings)
        pose_row.pack(fill="x", padx=8, pady=(2, 6))
        ttk.Label(pose_row, text="UFRAME").pack(side="left", padx=(0, 2))
        ttk.Entry(pose_row, textvariable=self.uframe_var, width=24).pack(side="left", padx=(0, 10))
        ttk.Label(pose_row, text="UTOOL").pack(side="left", padx=(0, 2))
        ttk.Entry(pose_row, textvariable=self.utool_var, width=24).pack(side="left", padx=(0, 10))
        ttk.Label(pose_row, text="格式 X,Y,Z,W,P,R；留空默认全 0", style="Hint.TLabel").pack(side="left")

        action_row = ttk.Frame(self.tab_convert)
        action_row.pack(fill="x", padx=8, pady=4)
        self.start_button = ttk.Button(
            action_row, text="开始转换", command=self._on_start_convert, style="Primary.TButton"
        )
        self.start_button.pack(side="left", padx=(0, 8))
        self.open_dir_button = ttk.Button(
            action_row, text="打开输出目录", command=self._open_output_dir, state="disabled"
        )
        self.open_dir_button.pack(side="left", padx=(0, 8))
        self.open_csv_button = ttk.Button(
            action_row, text="打开 CSV 报告", command=self._open_csv_report, state="disabled"
        )
        self.open_csv_button.pack(side="left", padx=(0, 12))
        self.progress_bar = ttk.Progressbar(
            action_row, variable=self.progress_var, maximum=100.0, mode="determinate", length=220
        )
        self.progress_bar.pack(side="left", padx=(0, 8))
        ttk.Label(action_row, textvariable=self.status_var).pack(side="left", fill="x", expand=True)

        self.results_pane = ttk.PanedWindow(self.tab_convert, orient="vertical")
        self.results_pane.pack(fill="both", expand=True, padx=8, pady=(4, 8))

        tree_frame = ttk.Frame(self.results_pane)
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(tree_frame, columns=TREE_COLUMNS, show="headings", selectmode="browse", height=7)
        for col, heading, width, anchor in TREE_HEADINGS:
            self.tree.heading(col, text=heading)
            self.tree.column(col, width=width, anchor=anchor, stretch=True)
        y_scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        x_scroll = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        detail_frame = ttk.Frame(self.results_pane)
        ttk.Label(detail_frame, text="明细 / 告警 / 日志（点击上方表格行查看该文件详情）").pack(
            anchor="w", padx=2, pady=(2, 2)
        )
        self.detail_text = scrolledtext.ScrolledText(detail_frame, height=10, font=FONT_MONO, wrap="word")
        self.detail_text.pack(fill="both", expand=True)
        self._init_text_tags(self.detail_text)

        self.results_pane.add(tree_frame, weight=3)
        self.results_pane.add(detail_frame, weight=2)

    def _build_point_tab(self) -> None:
        """页签二：左栏逆解转 125L，右栏正解对比。"""
        self.tab_point.columnconfigure(0, weight=1)
        self.tab_point.columnconfigure(1, weight=1)
        self.tab_point.rowconfigure(0, weight=1)

        left = ttk.LabelFrame(self.tab_point, text="笛卡尔 -> 关节角 & 125L")
        left.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)
        left.rowconfigure(5, weight=1)
        left.columnconfigure(1, weight=1)
        left.columnconfigure(3, weight=1)
        inv_labels = (("X", "x"), ("Y", "y"), ("Z", "z"), ("W", "w"), ("P", "p"), ("R", "r"))
        for idx, (label, key) in enumerate(inv_labels):
            row = idx // 2
            col = (idx % 2) * 2
            ttk.Label(left, text=label).grid(row=row, column=col, sticky="e", padx=(8, 2), pady=4)
            ttk.Entry(left, textvariable=self.inv_vars[key], width=14).grid(
                row=row, column=col + 1, sticky="w", padx=(0, 8), pady=4
            )
        ttk.Label(left, text="CONFIG").grid(row=3, column=0, sticky="e", padx=(8, 2), pady=4)
        ttk.Entry(left, textvariable=self.inv_config_var).grid(
            row=3, column=1, columnspan=3, sticky="ew", padx=(0, 8), pady=4
        )
        ttk.Button(left, text="逆解并转 125L", command=self._on_inverse_click).grid(
            row=4, column=0, columnspan=4, sticky="ew", padx=8, pady=(4, 6)
        )
        self.inv_text = scrolledtext.ScrolledText(left, height=16, font=FONT_MONO, wrap="word")
        self.inv_text.grid(row=5, column=0, columnspan=4, sticky="nsew", padx=8, pady=(0, 4))
        self._init_text_tags(self.inv_text)
        ttk.Button(left, text="复制结果", command=self._copy_inverse_result).grid(
            row=6, column=0, columnspan=4, sticky="e", padx=8, pady=(0, 8)
        )

        right = ttk.LabelFrame(self.tab_point, text="关节角 -> 210F & 125L 正解对比")
        right.grid(row=0, column=1, sticky="nsew", padx=(4, 8), pady=8)
        right.rowconfigure(4, weight=1)
        right.columnconfigure(1, weight=1)
        right.columnconfigure(3, weight=1)
        for idx, var in enumerate(self.fk_vars):
            row = idx // 2
            col = (idx % 2) * 2
            ttk.Label(right, text=f"J{idx + 1}").grid(row=row, column=col, sticky="e", padx=(8, 2), pady=4)
            ttk.Entry(right, textvariable=var, width=14).grid(
                row=row, column=col + 1, sticky="w", padx=(0, 8), pady=4
            )
        ttk.Button(right, text="计算正解对比", command=self._on_forward_click).grid(
            row=3, column=0, columnspan=4, sticky="ew", padx=8, pady=(4, 6)
        )
        self.fk_text = scrolledtext.ScrolledText(right, height=16, font=FONT_MONO, wrap="word")
        self.fk_text.grid(row=4, column=0, columnspan=4, sticky="nsew", padx=8, pady=(0, 8))
        self._init_text_tags(self.fk_text)

    def _build_verify_tab(self) -> None:
        """页签三：基准点精度自检。"""
        top = ttk.Frame(self.tab_verify)
        top.pack(fill="x", padx=8, pady=(8, 4))
        ttk.Button(top, text="运行精度自检", command=self._on_verify_click).pack(side="left", padx=(0, 10))
        ttk.Label(
            top,
            text="校验 12 组 210F 实测点、4 组 125L 仿真点与 8 组新真机 125L 实测点，切换本页首次自动运行",
            style="Hint.TLabel",
        ).pack(side="left")
        self.verify_text = scrolledtext.ScrolledText(self.tab_verify, font=FONT_MONO, wrap="none")
        self.verify_text.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self._init_text_tags(self.verify_text)

    # ------- 文本控件辅助 -------

    @staticmethod
    def _init_text_tags(widget: tk.Text) -> None:
        """为日志文本控件注册 ok/warn/err 配色标签。"""
        widget.tag_configure("ok", foreground="#1a7f37")
        widget.tag_configure("warn", foreground="#b26a00")
        widget.tag_configure("err", foreground="#c62828")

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

    # ------- 设置与同步构建 ConvertOptions -------

    def update_preset_label(self) -> None:
        """刷新机型预设连杆值显示。"""
        src_name = self.source_model_var.get().strip() or "210F"
        dst_name = self.target_model_var.get().strip() or "125L"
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
        out_dir = Path(output_raw)

        self._converting = True
        self.start_button.configure(state="disabled")
        self.open_dir_button.configure(state="disabled")
        self.open_csv_button.configure(state="disabled")
        self.progress_var.set(0.0)
        self.status_var.set("正在准备转换...")
        self._clear_results()
        self._show_detail([("ok", f"开始转换: {src_path} -> {out_dir}")])
        worker = threading.Thread(
            target=self._convert_worker,
            args=(src_path, out_dir, options, emit_joint, emit_target, recursive, write_report),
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
        self.status_var.set("转换失败")
        self._show_detail([("err", f"转换失败: {message}")])
        messagebox.showerror("转换失败", message)

    def _populate_report(self, report: BatchConversionReport) -> None:
        """填充文件汇总表与默认汇总日志。"""
        self._clear_results()
        for rec in report.files:
            res = rec.result
            if res.failed_count > 0 or res.errors:  # 状态：存在失败点标红状态
                status = "失败"
            elif res.warnings:  # 状态：仅告警标黄状态
                status = "告警"
            else:
                status = "正常"
            iid = self.tree.insert(
                "",
                "end",
                values=(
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
                ),
            )
            self._records[iid] = rec

        lines: list[tuple[str, str]] = [
            ("ok", "=== 本次转换汇总 ==="),
            ("ok", f"输入路径: {report.input_path}"),
            ("ok", f"输出目录: {report.output_dir}"),
            ("ok", f"目标机型: {report.target_model}"),
            ("ok", f"保脉冲换算: {'开启' if report.preserve_pulses else '关闭'}"),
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
        if report.report_json is not None:  # 状态：报告路径存在才显示
            lines.append(("ok", f"JSON 报告: {report.report_json}"))
        if report.report_csv is not None:
            lines.append(("ok", f"CSV 报告: {report.report_csv}"))
        if report.skipped_files:  # 状态：列出跳过的非 TP 日志
            lines.append(("warn", "--- 跳过日志列表 ---"))
            for item in report.skipped_files:
                lines.append(("warn", f"  {item}"))
        if report.total_warnings > 0:  # 状态：汇总全部告警明细
            lines.append(("warn", "--- 告警明细 ---"))
            for rec in report.files:
                for msg in rec.result.warnings:
                    lines.append(("warn", f"  [{rec.relative_path}] {msg}"))
        else:
            lines.append(("ok", "无告警"))
        if report.total_errors > 0:  # 状态：汇总全部错误明细
            lines.append(("err", "--- 错误明细 ---"))
            for rec in report.files:
                for msg in rec.result.errors:
                    lines.append(("err", f"  [{rec.relative_path}] {msg}"))
        else:
            lines.append(("ok", "无错误"))
        self._show_detail(lines)

    def _on_tree_select(self, _event: object = None) -> None:
        """点击表格行时展示对应文件的告警/错误/前 40 点摘要。"""
        selection = self.tree.selection()
        if not selection:  # 状态：无选中项不刷新
            return
        rec = self._records.get(selection[0])
        if rec is None:  # 状态：非结果行忽略
            return
        self._show_detail(self._file_detail_lines(rec))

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
            ("ok", f"关节版输出: {rec.joint_out or '未写出'}"),
            ("ok", f"125L 笛卡尔输出: {rec.target_out or '未写出'}"),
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
        self._open_path(target, "打开输出目录")

    def _open_csv_report(self) -> None:
        csv_path = self._last_report.report_csv if self._last_report is not None else None
        self._open_path(csv_path, "打开 CSV 报告")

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
        if self.notebook.index("current") == 2 and not self._selftest_ran:  # 状态：仅首次自动触发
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
                progress_callback=lambda done, total, name: events.append((done, total, name)),
            )
            if not report.files:  # 状态：转换结果为空视为失败
                raise RuntimeError("转换结果为空")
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
