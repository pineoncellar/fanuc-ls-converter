"""@File gui_widgets.py
@Desc 极简渐进式披露界面组件与主题样式（精简页眉、细进度条、状态徽章与扁平按钮）
@Note 仅依赖标准库 tkinter；所有图标均由 Canvas 矢量绘制，严禁使用任何 Emoji 字符
"""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

# ------- 颜色常量 -------
BG_APP = "#F5F7FA"
BG_CARD = "#FFFFFF"
BORDER_CARD = "#E2E8F0"
BG_HERO = "#FFFFFF"
BG_TERM = "#0F172A"
FG_TERM = "#E2E8F0"
GOLD = "#F5B800"
GOLD_HOVER = "#FFD04D"
CYAN = "#0284C7"
BLUE = "#2563EB"
BLUE_HOVER = "#1D4ED8"
BLUE_BG = "#EFF6FF"
BLUE_BORDER = "#BFDBFE"
GREEN = "#16A34A"
GREEN_BG = "#F0FDF4"
GREEN_BORDER = "#BBF7D0"
AMBER = "#D97706"
AMBER_BG = "#FFFBEB"
AMBER_BORDER = "#FDE68A"
RED = "#DC2626"
RED_BG = "#FEF2F2"
RED_BORDER = "#FECACA"
TEXT_MAIN = "#0F172A"
TEXT_MUTED = "#64748B"


# ------- 路径与图标 -------
def resolve_asset_path(name: str) -> Path:
    """解析资源文件路径，兼容 PyInstaller 打包目录。"""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidate = Path(meipass) / "fanuc_ls_converter" / "assets" / name
        # 状态：打包目录存在资源时优先使用
        if candidate.exists():
            return candidate
    return Path(__file__).resolve().parent / "assets" / name


def apply_window_icon(window: tk.Misc) -> tk.PhotoImage | None:
    """为窗口设置 ico / png 图标，并返回 PhotoImage 强引用。"""
    ico_path = resolve_asset_path("app_icon.ico")
    png_path = resolve_asset_path("app_icon.png")
    # 状态：ico 图标存在时尝试设置
    if ico_path.exists():
        try:
            window.iconbitmap(str(ico_path))
        except Exception:
            pass
    photo = None
    # 状态：png 图标存在时尝试设置
    if png_path.exists():
        try:
            photo = tk.PhotoImage(file=str(png_path))
            window.iconphoto(True, photo)
        except Exception:
            photo = None
    return photo


def load_header_icon(size_subsample: int = 1) -> tk.PhotoImage | None:
    """加载页眉小图标，可按整数倍降采样以保持精简页眉高度。"""
    png_path = resolve_asset_path("app_icon.png")
    # 状态：图标文件不存在时返回空
    if not png_path.exists():
        return None
    try:
        photo = tk.PhotoImage(file=str(png_path))
        if size_subsample > 1:
            photo = photo.subsample(size_subsample, size_subsample)
        return photo
    except Exception:
        return None


# ------- 主题样式 -------
def configure_industrial_style(
    root: tk.Misc,
    font_ui: tuple,
    font_bold: tuple,
    font_mono: tuple,
) -> ttk.Style:
    """配置精简 ttk 样式并修复 Windows 下 Treeview 选中行颜色。"""
    try:
        root.configure(bg=BG_APP)
    except Exception:
        pass
    style = ttk.Style(root)
    theme = "vista" if "vista" in style.theme_names() else "clam"
    # 状态：主题可用时应用
    try:
        style.theme_use(theme)
    except Exception:
        pass
    style.configure("Treeview", font=font_ui, rowheight=30, borderwidth=0)
    style.configure("Treeview.Heading", font=font_bold)
    style.configure("Hint.TLabel", foreground=TEXT_MUTED)
    style.configure("Mono.TLabel", font=font_mono)
    style.configure("Card.TFrame", background=BG_CARD)

    style.configure("Shop.TNotebook", background=BG_APP, borderwidth=0, tabmargins=0)
    # 状态：现场简洁模式下隐藏单页签栏
    try:
        style.layout("Shop.TNotebook.Tab", [])
    except tk.TclError:
        pass

    style.configure("Card.TCheckbutton", background=BG_CARD, foreground=TEXT_MAIN, font=font_ui)
    style.configure("Subtle.TCheckbutton", background="#F8FAFC", foreground=TEXT_MAIN, font=font_ui)
    style.configure("Card.TRadiobutton", background="#F8FAFC", foreground=TEXT_MAIN, font=font_ui)

    def fixed_map(option: str):
        return [
            elm
            for elm in style.map("Treeview", query_opt=option)
            # 状态：剔除 Tcl/Tk 8.6 会覆盖标签颜色的默认选中状态
            if elm[:2] != ("!disabled", "!selected")
        ]

    style.map(
        "Treeview",
        foreground=fixed_map("foreground") + [("selected", "#FFFFFF")],
        background=fixed_map("background") + [("selected", BLUE)],
    )
    return style


# ------- 基础绘图 -------
def _draw_pill(
    canvas: tk.Canvas,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    fill: str = "",
    outline: str = "",
    width: int = 1,
    tags: tuple = (),
) -> None:
    """使用 Canvas 图元绘制胶囊形圆点块。"""
    if x2 <= x1 or y2 <= y1:
        # 状态：尺寸无效时直接返回
        return
    pill_w = x2 - x1
    pill_h = y2 - y1
    radius = min(pill_h / 2.0, pill_w / 2.0)
    # 状态：填充绘制
    if fill:
        if pill_w <= pill_h:
            canvas.create_oval(x1, y1, x2, y2, fill=fill, outline="", tags=tags)
        else:
            canvas.create_oval(
                x1, y1, x1 + 2 * radius, y2, fill=fill, outline="", tags=tags
            )
            canvas.create_oval(
                x2 - 2 * radius, y1, x2, y2, fill=fill, outline="", tags=tags
            )
            canvas.create_rectangle(
                x1 + radius, y1, x2 - radius, y2, fill=fill, outline="", tags=tags
            )
    # 状态：描边绘制
    if outline and width:
        if pill_w <= pill_h:
            canvas.create_oval(
                x1, y1, x2, y2, outline=outline, width=width, tags=tags
            )
        else:
            canvas.create_arc(
                x1,
                y1,
                x1 + 2 * radius,
                y2,
                start=90,
                extent=180,
                style="arc",
                outline=outline,
                width=width,
                tags=tags,
            )
            canvas.create_arc(
                x2 - 2 * radius,
                y1,
                x2,
                y2,
                start=-90,
                extent=180,
                style="arc",
                outline=outline,
                width=width,
                tags=tags,
            )
            canvas.create_line(
                x1 + radius, y1, x2 - radius, y1, fill=outline, width=width, tags=tags
            )
            canvas.create_line(
                x1 + radius, y2, x2 - radius, y2, fill=outline, width=width, tags=tags
            )


# ------- 动作按钮 -------
def make_action_button(
    parent: tk.Widget,
    text: str,
    command,
    *,
    kind: str = "secondary",
    font: tuple = ("Microsoft YaHei UI", 9),
    padx: int = 12,
    pady: int = 5,
) -> tk.Button:
    """创建扁平无黑边的现代按钮，支持主色、成功、幽灵、暗色与次级样式。"""
    # 状态：按按钮类型选择配色
    if kind == "primary":
        base_bg = BLUE
        hover_bg = BLUE_HOVER
        fg = "#FFFFFF"
        active_bg = BLUE_HOVER
        active_fg = "#FFFFFF"
        disabled_fg = "#94A3B8"
    elif kind == "success":
        base_bg = GREEN
        hover_bg = "#15803D"
        fg = "#FFFFFF"
        active_bg = "#15803D"
        active_fg = "#FFFFFF"
        disabled_fg = "#94A3B8"
    elif kind == "ghost":
        base_bg = BG_CARD
        hover_bg = "#F1F5F9"
        fg = TEXT_MUTED
        active_bg = "#F1F5F9"
        active_fg = TEXT_MAIN
        disabled_fg = "#94A3B8"
    elif kind == "dark":
        base_bg = "#1E293B"
        hover_bg = "#334155"
        fg = "#E2E8F0"
        active_bg = "#334155"
        active_fg = "#FFFFFF"
        disabled_fg = "#64748B"
    else:
        base_bg = "#F1F5F9"
        hover_bg = "#E2E8F0"
        fg = "#334155"
        active_bg = "#E2E8F0"
        active_fg = TEXT_MAIN
        disabled_fg = "#94A3B8"

    btn = tk.Button(
        parent,
        text=text,
        command=command,
        cursor="hand2",
        font=font,
        padx=padx,
        pady=pady,
        bg=base_bg,
        fg=fg,
        activebackground=active_bg,
        activeforeground=active_fg,
        disabledforeground=disabled_fg,
        relief="flat",
        bd=0,
        highlightthickness=0,
    )
    setattr(btn, "_base_bg", base_bg)
    setattr(btn, "_hover_bg", hover_bg)

    def on_enter(_event) -> None:
        # 状态：禁用时不响应悬停
        if str(btn["state"]) != "disabled":
            btn.configure(bg=getattr(btn, "_hover_bg", hover_bg))

    def on_leave(_event) -> None:
        # 状态：禁用时不恢复背景
        if str(btn["state"]) != "disabled":
            btn.configure(bg=getattr(btn, "_base_bg", base_bg))

    btn.bind("<Enter>", on_enter)
    btn.bind("<Leave>", on_leave)
    return btn


# ------- 精简页眉 -------
class MinimalHeader(tk.Frame):
    """白底极简页眉：图标、标题、型号标签与单个工程师模式切换按钮。"""

    def __init__(
        self,
        parent: tk.Widget,
        *,
        icon_photo: tk.PhotoImage | None = None,
        on_toggle_mode,
    ) -> None:
        super().__init__(parent, bg=BG_CARD, highlightthickness=0)
        self._icon_photo = icon_photo
        self._header_icon = None
        self._engineer_enabled = False

        body = tk.Frame(self, bg=BG_CARD)
        body.pack(fill="x", padx=20, pady=10)

        self.mode_button = make_action_button(
            body,
            "工程师工具",
            on_toggle_mode,
            kind="secondary",
            font=("Microsoft YaHei UI", 9),
            padx=12,
            pady=4,
        )
        self.mode_button.pack(side="right", padx=(8, 0))

        if icon_photo is not None:
            try:
                # 状态：将 48x48 图标降采样以保持页眉紧凑
                if icon_photo.width() > 28:
                    self._header_icon = icon_photo.subsample(2, 2)
                else:
                    self._header_icon = icon_photo
            except Exception:
                self._header_icon = icon_photo
            if self._header_icon is not None:
                icon_label = tk.Label(body, image=self._header_icon, bg=BG_CARD)
                icon_label.pack(side="left", padx=(0, 8))

        tk.Label(
            body,
            text="FANUC 程序转换工具",
            bg=BG_CARD,
            fg=TEXT_MAIN,
            font=("Microsoft YaHei UI", 12, "bold"),
        ).pack(side="left")
        tk.Label(
            body,
            text="210F -> 125L",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left", padx=(8, 0))

        tk.Frame(self, bg=BORDER_CARD, height=1).pack(fill="x")

    def set_engineer_mode(self, enabled: bool) -> None:
        """更新工程师模式切换按钮文案与强调色。"""
        self._engineer_enabled = bool(enabled)
        # 状态：开启工程师模式时使用浅蓝强调
        if enabled:
            self.mode_button.configure(
                text="返回简洁视图",
                bg=BLUE_BG,
                fg=BLUE,
                activebackground="#DBEAFE",
                activeforeground=BLUE,
            )
            setattr(self.mode_button, "_base_bg", BLUE_BG)
            setattr(self.mode_button, "_hover_bg", "#DBEAFE")
        else:
            self.mode_button.configure(
                text="工程师工具",
                bg="#F1F5F9",
                fg="#334155",
                activebackground="#E2E8F0",
                activeforeground=TEXT_MAIN,
            )
            setattr(self.mode_button, "_base_bg", "#F1F5F9")
            setattr(self.mode_button, "_hover_bg", "#E2E8F0")


# ------- 细进度条 -------
class SlimProgressBar(tk.Canvas):
    """6px 极简圆角进度条，绑定 DoubleVar，不在条内堆叠文字。"""

    def __init__(
        self,
        parent: tk.Widget,
        variable: tk.DoubleVar,
        height: int = 6,
    ) -> None:
        super().__init__(
            parent,
            bg=BG_CARD,
            highlightthickness=0,
            bd=0,
            height=height,
        )
        self._variable = variable
        self._bar_height = height
        self._tone = "idle"
        self._trace_id = variable.trace_add("write", self._on_variable_change)
        self.bind("<Configure>", self._on_configure)
        self.bind("<Destroy>", self._on_destroy)
        self._redraw()

    def _on_configure(self, event) -> None:
        # 状态：尺寸有效时重绘进度条
        if event.width > 1:
            self._redraw()

    def _on_destroy(self, event) -> None:
        # 状态：组件销毁时移除变量监听
        if event.widget is self and self._trace_id is not None:
            try:
                self._variable.trace_remove("write", self._trace_id)
            except Exception:
                pass
            self._trace_id = None

    def _on_variable_change(self, *_args) -> None:
        # 状态：变量变化时触发重绘
        try:
            if self.winfo_exists():
                self._redraw()
        except tk.TclError:
            pass

    def _tone_color(self) -> str:
        # 状态：按状态选择填充色
        if self._tone == "pass":
            return GREEN
        if self._tone == "warn":
            return AMBER
        if self._tone == "fail":
            return RED
        return BLUE

    def _redraw(self) -> None:
        try:
            width = self.winfo_width()
            height = self.winfo_height()
        except tk.TclError:
            return
        # 状态：未完成布局时使用兜底尺寸
        if width <= 1:
            width = 260
        if height <= 1:
            height = self._bar_height
        w = float(width)
        h = float(height)
        self.delete("all")

        x1, y1, x2, y2 = 0.0, 0.0, w, h
        if x2 <= x1 or y2 <= y1:
            return
        _draw_pill(self, x1, y1, x2, y2, fill="#E2E8F0", tags=("track",))

        try:
            pct = float(self._variable.get())
        except (tk.TclError, ValueError, TypeError):
            pct = 0.0
        # 状态：百分比钳制到有效范围
        pct = max(0.0, min(100.0, pct))
        fill_x2 = x1 + (x2 - x1) * pct / 100.0
        if pct > 0.0:
            _draw_pill(
                self,
                x1,
                y1,
                max(x1 + 1.0, fill_x2),
                y2,
                fill=self._tone_color(),
                tags=("fill",),
            )

    def set_tone(self, state: str) -> None:
        """设置进度条状态配色。"""
        if state not in ("idle", "running", "pass", "warn", "fail"):
            # 状态：未知状态归并到默认蓝色
            state = "idle"
        self._tone = state
        self._redraw()


# ------- 状态徽章 -------
class StatusEmblem(tk.Canvas):
    """极简扁平状态圆徽章。"""

    def __init__(self, parent: tk.Widget, size: int = 26) -> None:
        super().__init__(
            parent,
            width=size,
            height=size,
            highlightthickness=0,
            bg=BG_CARD,
        )
        self._emblem_size = size
        self.set_state("idle", BG_CARD)

    def set_state(self, state: str, bg_color: str) -> None:
        """设置状态图形与画布背景色。"""
        if state not in ("idle", "running", "pass", "warn", "fail"):
            # 状态：未知状态归并到空闲
            state = "idle"
        self.configure(bg=bg_color)
        self.delete("all")

        size = float(self._emblem_size)
        cx = size / 2.0
        cy = size / 2.0
        r = size * 0.42
        box = (cx - r, cy - r, cx + r, cy + r)

        # 状态：空闲或运行显示蓝色圆徽
        if state in ("idle", "running"):
            self.create_oval(box, fill=BLUE, outline="")
            return

        # 状态：通过显示绿色圆与白色对勾
        if state == "pass":
            self.create_oval(box, fill=GREEN, outline="")
            self.create_line(
                cx - r * 0.45,
                cy + r * 0.02,
                cx - r * 0.12,
                cy + r * 0.35,
                cx + r * 0.48,
                cy - r * 0.34,
                fill="#FFFFFF",
                width=max(2.0, size * 0.10),
                capstyle=tk.ROUND,
                joinstyle=tk.ROUND,
            )
            return

        # 状态：警告显示琥珀色圆与感叹号
        if state == "warn":
            self.create_oval(box, fill=AMBER, outline="")
            self.create_line(
                cx,
                cy - r * 0.52,
                cx,
                cy + r * 0.10,
                fill="#FFFFFF",
                width=max(2.2, size * 0.12),
                capstyle=tk.ROUND,
            )
            dot_r = r * 0.14
            dot_cy = cy + r * 0.43
            self.create_oval(
                cx - dot_r,
                dot_cy - dot_r,
                cx + dot_r,
                dot_cy + dot_r,
                fill="#FFFFFF",
                outline="",
            )
            return

        # 状态：失败显示红色圆与叉号
        self.create_oval(box, fill=RED, outline="")
        cross_w = max(2.2, size * 0.11)
        self.create_line(
            cx - r * 0.38,
            cy - r * 0.38,
            cx + r * 0.38,
            cy + r * 0.38,
            fill="#FFFFFF",
            width=cross_w,
            capstyle=tk.ROUND,
        )
        self.create_line(
            cx + r * 0.38,
            cy - r * 0.38,
            cx - r * 0.38,
            cy + r * 0.38,
            fill="#FFFFFF",
            width=cross_w,
            capstyle=tk.ROUND,
        )
