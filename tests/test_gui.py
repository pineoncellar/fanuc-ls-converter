"""gui 与进度回调测试：回调计数、自检入口、无头窗口表单/单点计算/精度自检。"""

from __future__ import annotations

import subprocess
import sys
import tkinter as tk
from pathlib import Path

import pytest

from fanuc_ls_converter import (
    ConvertOptions,
    convert_path,
    forward_kinematics,
    get_model,
    remap_joints_preserve_pulses,
)
from fanuc_ls_converter.gui import ConverterApp, SHOP_DISPLAY_COLUMNS, TREE_COLUMNS
from fanuc_ls_converter.gui_widgets import BLUE, resolve_asset_path
from fanuc_ls_converter.ls_io import format_gp1_cartesian

JOINT_HOME = (0.0, 0.0, 0.0, 0.0, -30.0, 0.0)


def _sample_ls(prog: str = "GUITEST1") -> str:
    """构建仅含一个可转换笛卡尔点的最小 TP 程序。"""
    model = get_model("210F")
    fk = forward_kinematics(JOINT_HOME, model)
    nl = "\r\n"
    body = format_gp1_cartesian(0, 0, fk.xyz_mm, fk.wpr_deg, fk.config.format(), newline=nl)
    return (
        f"/PROG  {prog}{nl}/ATTR{nl}FILE_NAME\t= OLD;{nl}/MN{nl}"
        f"   1:J P[1] 100% FINE    ;{nl}/POS{nl}"
        f"P[1]{{{nl}   GP1:{nl}{body}}};{nl}/END{nl}"
    )


def _repair_pose_ls(prog: str, target_joints: tuple[float, ...]) -> str:
    """按 125L 意图关节角反向保脉冲构建无导轨笛卡尔程序，用于触发 J2 超限 L2 修复。"""
    source_joints = remap_joints_preserve_pulses(
        target_joints, get_model("125L"), get_model("210F")
    )
    fk = forward_kinematics(source_joints, get_model("210F"))
    nl = "\r\n"
    body = format_gp1_cartesian(0, 1, fk.xyz_mm, fk.wpr_deg, fk.config.format(), newline=nl)
    return (
        f"/PROG  {prog}{nl}/ATTR{nl}FILE_NAME\t= OLD;{nl}/MN{nl}"
        f"   1:J P[1] 100% FINE    ;{nl}/POS{nl}"
        f"P[1]{{{nl}   GP1:{nl}{body}}};{nl}/END{nl}"
    )


def _write_sample(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("ascii"))
    return path


@pytest.fixture(scope="module")
def _tk_root():
    """整个模块仅创建并销毁一次隐藏的 Tk 根窗口，无图形环境时跳过测试。"""
    try:
        root = tk.Tk()
    except tk.TclError as exc:  # 状态：无图形环境跳过 GUI 用例
        pytest.skip(f"当前环境无法创建 Tk 窗口: {exc}")
    root.withdraw()
    try:
        yield root
    finally:
        try:
            root.destroy()
        except tk.TclError:  # 状态：窗口已销毁时忽略
            pass


@pytest.fixture()
def app(_tk_root):
    """在模块级 Tk 根窗口上创建并回收无头 ConverterApp 实例。"""
    win = tk.Toplevel(_tk_root)
    win.withdraw()
    try:
        yield ConverterApp(win)
    finally:
        try:
            win.destroy()
        except tk.TclError:  # 状态：窗口已销毁时忽略
            pass


# ------- progress_callback 回调计数 -------


def test_progress_callback_directory_and_single_file(tmp_path):
    root = tmp_path / "batch"
    _write_sample(root / "A.LS", _sample_ls("GUITEST1"))
    _write_sample(root / "B.LS", _sample_ls("GUITEST2"))
    _write_sample(root / "erract.ls", "1: alarm log\r\n/POS\r\n")

    events: list[tuple[int, int, str]] = []
    report = convert_path(
        root,
        tmp_path / "out_dir",
        ConvertOptions(),
        progress_callback=lambda done, total, name: events.append((done, total, name)),
    )
    assert report.total_files == 2
    assert len(events) == 3  # 状态：两个程序加一个被跳过的日志
    assert [(done, total) for done, total, _ in events] == [(1, 3), (2, 3), (3, 3)]
    assert [name for _, _, name in events] == ["A.LS", "B.LS", "erract.ls"]
    assert list(report.skipped_files) == ["erract.ls"]

    single_events: list[tuple[int, int, str]] = []
    convert_path(
        root / "A.LS",
        tmp_path / "out_single",
        ConvertOptions(),
        progress_callback=lambda done, total, name: single_events.append((done, total, name)),
    )
    assert single_events == [(1, 1, "A.LS")]


# ------- self-test 入口 -------


def _run_gui_self_test(*args: str) -> subprocess.CompletedProcess:
    """在独立子进程中运行 GUI 自检，同时验证 python -m 模块入口。"""
    return subprocess.run(
        [sys.executable, "-m", "fanuc_ls_converter.gui", "--self-test", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_gui_self_test_basic():
    proc = _run_gui_self_test()
    assert proc.returncode == 0, proc.stderr
    assert "GUI_SELF_TEST_OK" in proc.stdout


def test_gui_self_test_with_conversion(tmp_path):
    src = _write_sample(tmp_path / "src" / "GUITEST1.LS", _sample_ls("GUITEST1"))
    out = tmp_path / "out"
    proc = _run_gui_self_test(str(src), str(out))
    assert proc.returncode == 0, proc.stderr
    assert "GUI_SELF_TEST_OK" in proc.stdout
    assert (out / "125l" / "GUITEST1.LS").exists()
    assert (out / "tp" / "GUITEST1.tp").exists()
    assert (out / "conversion_report.csv").exists()
    assert not (out / "joint").exists()


# ------- 无头 ConverterApp 逻辑 -------


def test_default_output_derivation_and_prefill(app, tmp_path):
    file_path = _write_sample(tmp_path / "prog" / "GUITEST1.LS", _sample_ls("GUITEST1"))
    app.prefill_input(str(file_path))
    assert app.input_var.get() == str(file_path)
    assert Path(app.output_var.get()) == tmp_path / "prog" / "converted"

    dir_path = tmp_path / "batch"
    dir_path.mkdir()
    app.prefill_input(str(dir_path))
    assert Path(app.output_var.get()) == tmp_path / "batch_converted"


def test_build_convert_options_from_form(app):
    options = app.build_convert_options()
    assert options == ConvertOptions()
    assert options.preserve_pulses is True
    assert app.preserve_pulses_var.get() is True
    assert app.preset_label_var.get().find("1280") >= 0
    assert app.preset_label_var.get().find("1730") >= 0
    assert app.preset_label_var.get().find("保脉冲: 开启") >= 0
    assert app.report_var.get() is True
    assert app.mode_var.get() == "cart"

    app.preserve_pulses_var.set(False)
    app.update_preset_label()
    assert app.build_convert_options().preserve_pulses is False
    assert app.preset_label_var.get().find("保脉冲: 关闭") >= 0
    app.preserve_pulses_var.set(True)
    app.update_preset_label()

    app.source_model_var.set("165F")
    app.target_model_var.set("125L")
    app.source_d4_var.set("1300")
    app.source_d6_var.set("240")
    app.uframe_var.set("100, 200, 0, 0, 0, 90")
    app.utool_var.set("")
    app.sync_var.set(True)
    app.convert_joint_var.set(True)
    app.update_preset_label()
    options = app.build_convert_options()
    assert options.source_model == "165F"
    assert options.source_d4_mm == 1300.0
    assert options.source_d6_mm == 240.0
    assert options.target_d4_mm is None
    assert options.target_d6_mm is None
    assert options.uframe_xyzwpr == (100.0, 200.0, 0.0, 0.0, 0.0, 90.0)
    assert options.utool_xyzwpr is None
    assert options.sync_filename is True
    assert options.convert_existing_joint_in_target is True
    assert "165F" in app.preset_label_var.get()

    app.source_d4_var.set("abc")
    with pytest.raises(ValueError):
        app.build_convert_options()
    app.source_d4_var.set("")
    app.uframe_var.set("1, 2, 3")
    with pytest.raises(ValueError):
        app.build_convert_options()
    app.uframe_var.set("")
    app.source_model_var.set("BAD")
    with pytest.raises(ValueError):
        app.build_convert_options()


def test_auto_repair_toggle_default_and_strategy(app):
    assert app.auto_repair_var.get() is True
    assert app.build_convert_options().auto_repair_limits is True
    assert "自动调整超限点(L1/L2)开启" in app.strategy_var.get()

    app.auto_repair_var.set(False)
    app._refresh_strategy_text()
    assert app.build_convert_options().auto_repair_limits is False
    assert "自动调整超限点关闭" in app.strategy_var.get()
    app.auto_repair_var.set(True)
    app._refresh_strategy_text()
    assert app.build_convert_options().auto_repair_limits is True


def test_emit_tp_toggle_default_and_strategy(app):
    assert app.emit_tp_var.get() is True
    assert "125L LS + TP" in app.strategy_var.get()

    app.emit_tp_var.set(False)
    app._refresh_strategy_text()
    assert "仅输出 125L LS" in app.strategy_var.get()
    app.emit_tp_var.set(True)
    app._refresh_strategy_text()
    assert "125L LS + TP" in app.strategy_var.get()


def test_gui_tp_report_success_and_error_display(app, tmp_path):
    src = _write_sample(tmp_path / "ok" / "GUITEST1.LS", _sample_ls("GUITEST1"))
    ok_report = convert_path(src, tmp_path / "out_ok", app.build_convert_options(), emit_tp=True)
    assert ok_report.emit_tp is True
    assert ok_report.total_tp_compiled == 1
    assert ok_report.total_tp_failed == 0
    app._populate_report(ok_report)
    summary = app.detail_text.get("1.0", "end")
    assert "TP 编译:" in summary
    assert ".TP" in app.verdict_desc_var.get()
    children = app.tree.get_children()
    assert app.tree.item(children[0], "values")[-1] == "通过"
    app.tree.selection_set(children[0])
    app._on_tree_select()
    assert "TP 输出:" in app.detail_text.get("1.0", "end")
    assert "已编译 .TP" in app.file_verdict_var.get()

    bad_src = _write_sample(tmp_path / "bad" / "LONGNAME.LS", _sample_ls("LONGPROGNAME"))
    bad_report = convert_path(
        bad_src, tmp_path / "out_bad", app.build_convert_options(), emit_tp=True, tp_strict=True
    )
    assert bad_report.total_tp_failed == 1
    app._populate_report(bad_report)
    children = app.tree.get_children()
    assert app.tree.item(children[0], "values")[-1] == "TP编译失败"
    assert "禁止拷贝上机" in app.verdict_title_var.get()
    app.tree.selection_set(children[0])
    app._on_tree_select()
    assert "TP 编译失败" in app.file_verdict_var.get()
    assert "TP 编译错误" in app.detail_text.get("1.0", "end")


def test_rail_sign_option(app):
    assert app.build_convert_options().rail_axis_sign == 1.0
    app.rail_sign_var.set("-1.0")
    assert app.build_convert_options().rail_axis_sign == -1.0
    app.rail_sign_var.set("+1.0")
    assert app.build_convert_options().rail_axis_sign == 1.0


def test_auto_repair_report_summary_and_detail(app, tmp_path):
    src = _write_sample(
        tmp_path / "src" / "L2POSE.LS",
        _repair_pose_ls("L2POSE", (40.0, 77.0, -40.0, 10.0, -50.0, 20.0)),
    )
    report = convert_path(src, tmp_path / "out", app.build_convert_options())
    assert report.auto_repair_limits is True
    assert report.total_repaired_l2 == 1
    app._populate_report(report)

    summary = app.detail_text.get("1.0", "end")
    assert "超限自动调整: 开启" in summary
    assert "自动调整点数: L1 无损 0 | L2 微调 1" in summary

    children = app.tree.get_children()
    app.tree.selection_set(children[0])
    app._on_tree_select()
    verdict = app.file_verdict_var.get()
    assert "已自动调整 1 个超限点" in verdict
    assert "L1 无损 0 / L2 微调 1" in verdict
    detail = app.detail_text.get("1.0", "end")
    assert "自动调整: L1 无损 0 | L2 微调 1" in detail
    assert "[L2_POSE]" in detail
    assert "ΔP=" in detail


def test_high_risk_and_wjnt_report_display(app, tmp_path):
    src = _write_sample(
        tmp_path / "src" / "HIGHRISK.LS",
        _repair_pose_ls("HIGHRISK", (10.0, 20.0, -40.0, 10.0, 150.0, 20.0)),
    )
    report = convert_path(src, tmp_path / "out", app.build_convert_options())
    assert report.total_risk_high == 1
    assert report.files[0].result.high_risk_points == (1,)
    app._populate_report(report)

    children = app.tree.get_children()
    assert len(children) == 1
    assert app.tree.item(children[0], "values")[-1] == "含高风险"
    assert app.file_list_open_var.get() is True
    assert "高风险" in app.verdict_title_var.get()
    assert "T1" in app.verdict_title_var.get()
    summary = app.detail_text.get("1.0", "end")
    assert "WJNT 奇异点修复" in summary
    assert "风险分级点数(腕部/扫描球)" in summary
    assert "高风险点 [HIGHRISK.LS]" in summary

    app.tree.selection_set(children[0])
    app._on_tree_select()
    verdict = app.file_verdict_var.get()
    assert "P[" in verdict
    assert "提醒" in verdict
    detail = app.detail_text.get("1.0", "end")
    assert "风险分级" in detail
    assert "WJNT 奇异点修复" in detail
    assert "高风险点号清单: P[1]" in detail


def test_single_point_inverse_and_forward(app):
    inverse = app.calculate_cartesian_to_joint()
    expected = (-111.239, 26.073, -40.921, -69.138, -23.560, 28.632)
    assert max(abs(a - b) for a, b in zip(inverse["source_joints_deg"], expected)) < 0.01
    assert app.preserve_pulses_var.get() is True
    assert inverse["pulses_preserved"] is True
    assert max(abs(a - b) for a, b in zip(inverse["joints_deg"], expected)) > 0.01
    assert inverse["ik_pos_err_mm"] < 0.01
    assert inverse["ik_rot_err_deg"] < 0.01
    assert inverse["roundtrip_joint_err_deg"] < 0.01
    assert "J1=" in inverse["text"]
    inv_text = app.inv_text.get("1.0", "end")
    assert "源机型 210F 关节角" in inv_text
    assert "目标机型 125L 保脉冲关节角" in inv_text
    assert "125L CONFIG:" in inverse["text"]
    assert "UF : 0, UT : 0" in inverse["joint_block"]
    assert "CONFIG : '" in inverse["cartesian_block"]
    assert "125L XYZ" in inv_text

    # 关闭保脉冲后回到纯同关节角模式
    app.preserve_pulses_var.set(False)
    same_joint = app.calculate_cartesian_to_joint()
    assert same_joint["pulses_preserved"] is False
    assert max(abs(a - b) for a, b in zip(same_joint["joints_deg"], expected)) < 0.01
    assert "同关节角模式" in same_joint["text"]
    app.preserve_pulses_var.set(True)

    forward = app.calculate_forward_compare()
    assert max(abs(a - b) for a, b in zip(forward["fk_210f_xyz"], (1795.520, 0.020, 1182.485))) < 0.05
    assert max(abs(a - b) for a, b in zip(forward["fk_125l_xyz"], (2228.2, 0.0, 1192.5))) < 0.1
    dx, dy, dz = forward["delta_xyz"]
    assert abs(dx) > 400.0
    assert forward["delta_norm"] > 400.0
    assert "ΔX" in app.fk_text.get("1.0", "end")

    app.inv_vars["x"].set("bad")
    with pytest.raises(ValueError):
        app.calculate_cartesian_to_joint()
    app.inv_vars["x"].set("-657.166")
    app.inv_config_var.set("BAD")
    with pytest.raises(ValueError):
        app.calculate_cartesian_to_joint()
    app.inv_config_var.set("N U T, 0, 0, 0")
    app.fk_vars[0].set("x")
    with pytest.raises(ValueError):
        app.calculate_forward_compare()


def test_precision_selfcheck_and_report_population(app, tmp_path):
    assert app._selftest_ran is False
    report_text = app.run_precision_selfcheck()
    assert app._selftest_ran is True
    assert "210F 汇总" in report_text
    assert "125L 汇总" in report_text
    assert "210F_S01" in report_text
    assert "210F_C04" in report_text
    assert "新真机 125L 实测基准" in report_text
    assert "125L_R01" in report_text
    assert "新真机 125L 实测基准" in app.verify_text.get("1.0", "end")

    src = _write_sample(tmp_path / "src" / "GUITEST1.LS", _sample_ls("GUITEST1"))
    report = convert_path(src, tmp_path / "out", ConvertOptions())
    app._populate_report(report)
    children = app.tree.get_children()
    assert len(children) == 1
    assert app.tree.item(children[0], "values")[0] == "GUITEST1.LS"
    detail = app.detail_text.get("1.0", "end")
    assert "本次转换汇总" in detail
    assert "保脉冲换算: 开启" in detail
    assert "GUITEST1.LS" in detail

    app.tree.selection_set(children[0])
    app._on_tree_select()
    file_detail = app.detail_text.get("1.0", "end")
    assert "文件 GUITEST1.LS" in file_detail
    assert "前 40 个点位" in file_detail
    assert "P[1]" in file_detail


def test_single_point_preserve_limit_warning_tag(app):
    fk = forward_kinematics((0.0, 70.0, 0.0, 0.0, -30.0, 0.0), get_model("210F"))
    for key, value in zip(("x", "y", "z"), fk.xyz_mm):
        app.inv_vars[key].set(f"{value:.6f}")
    for key, value in zip(("w", "p", "r"), fk.wpr_deg):
        app.inv_vars[key].set(f"{value:.6f}")
    app.inv_config_var.set(fk.config.format())
    app.preserve_pulses_var.set(True)
    inverse = app.calculate_cartesian_to_joint()
    assert inverse["ik_pos_err_mm"] < 0.01
    content = app.inv_text.get("1.0", "end")
    assert "超出软限位" in content
    assert "软限位告警" in content
    pos = content.index("超出软限位")
    line_no = content[:pos].count("\n") + 1
    assert "warn" in app.inv_text.tag_names(f"{line_no}.0")


# ------- 图标、双模式与可视化报告 -------


def _pose_ls(
    prog: str,
    *,
    uf: int = 0,
    xyz: tuple[float, float, float] | None = None,
    wpr: tuple[float, float, float] | None = None,
    config: str = "N U T, 0, 0, 0",
) -> str:
    if xyz is None or wpr is None:  # 状态：默认取基准关节角正解位姿
        fk = forward_kinematics(JOINT_HOME, get_model("210F"))
        if xyz is None:
            xyz = fk.xyz_mm
        if wpr is None:
            wpr = fk.wpr_deg
    nl = "\r\n"
    body = format_gp1_cartesian(uf, 0, xyz, wpr, config, newline=nl)
    return (
        f"/PROG  {prog}{nl}/ATTR{nl}FILE_NAME\t= OLD;{nl}/MN{nl}"
        f"   1:J P[1] 100% FINE    ;{nl}/POS{nl}"
        f"P[1]{{{nl}   GP1:{nl}{body}}};{nl}/END{nl}"
    )


def test_resolve_asset_icons_exist():
    assert resolve_asset_path("app_icon.ico").exists()
    assert resolve_asset_path("app_icon.png").exists()


def test_shop_floor_default_mode_and_toggles(app):
    assert app.engineer_mode_var.get() is False
    assert tuple(app.tree["displaycolumns"]) == SHOP_DISPLAY_COLUMNS
    assert app.log_visible_var.get() is False
    assert bool(app.eng_adv_frame.winfo_manager()) is False

    app._toggle_log_drawer()
    assert app.log_visible_var.get() is True
    app._toggle_log_drawer()
    assert app.log_visible_var.get() is False

    app._toggle_engineer_mode()
    assert app.engineer_mode_var.get() is True
    assert tuple(app.tree["displaycolumns"]) == TREE_COLUMNS
    assert app.log_visible_var.get() is True
    assert bool(app.eng_adv_frame.winfo_manager()) is True
    assert str(app.notebook.tab(app.tab_point, "state")) == "normal"
    assert str(app.notebook.tab(app.tab_verify, "state")) == "normal"


def test_dashboard_verdict_and_filter_across_pass_warn_fail(app, tmp_path):
    # 初始未转换状态：结果区、文件清单与日志抽屉全部折叠
    assert app.results_visible_var.get() is False
    assert app.file_list_open_var.get() is False
    assert app.log_visible_var.get() is False

    # 干净 100% 通过批次：仅展示结论卡，文件清单保持收起
    pass_dir = tmp_path / "clean"
    _write_sample(pass_dir / "PASS.LS", _pose_ls("PASSPROG"))
    pass_report = convert_path(pass_dir, tmp_path / "out_clean", ConvertOptions())
    app._populate_report(pass_report)
    assert app.results_visible_var.get() is True
    assert app.file_list_open_var.get() is False
    assert "成功" in app.verdict_title_var.get()
    app._toggle_file_list()
    assert app.file_list_open_var.get() is True

    # 混合批次：存在告警/失败时自动展开 5 列精简清单
    src_dir = tmp_path / "batch"
    _write_sample(src_dir / "PASS.LS", _pose_ls("PASSPROG"))
    _write_sample(src_dir / "WARN.LS", _pose_ls("WARNPROG", uf=1))
    _write_sample(
        src_dir / "FAIL.LS",
        _pose_ls("FAILPROG", xyz=(99999.0, 0.0, 0.0)),
    )
    report = convert_path(src_dir, tmp_path / "out", ConvertOptions())
    app._populate_report(report)

    assert app.results_visible_var.get() is True
    assert app.file_list_open_var.get() is True
    assert "失败" in app.verdict_title_var.get()
    assert "禁止拷贝上机" in app.verdict_title_var.get()

    assert len(app.tree.get_children()) == 3

    app._on_filter_click("fail")
    fail_items = app.tree.get_children()
    assert len(fail_items) == 1
    assert app.tree.item(fail_items[0], "values")[0] == "FAIL.LS"
    assert app._filter_buttons["fail"].cget("bg") == BLUE
    app.tree.selection_set(fail_items[0])
    app._on_tree_select()
    assert "失败" in app.file_verdict_var.get()
    assert "禁止拷贝上机" in app.file_verdict_var.get()

    app._on_filter_click("warn")
    warn_items = app.tree.get_children()
    assert len(warn_items) == 1
    assert app.tree.item(warn_items[0], "values")[0] == "WARN.LS"
    assert app._filter_buttons["warn"].cget("bg") == BLUE
    app.tree.selection_set(warn_items[0])
    app._on_tree_select()
    assert "提醒" in app.file_verdict_var.get()

    app._on_filter_click("ok")
    ok_items = app.tree.get_children()
    assert len(ok_items) == 1
    assert app.tree.item(ok_items[0], "values")[0] == "PASS.LS"
    assert app._filter_buttons["ok"].cget("bg") == BLUE
    app.tree.selection_set(ok_items[0])
    app._on_tree_select()
    assert "检验通过" in app.file_verdict_var.get()

    app._on_filter_click("all")
    assert len(app.tree.get_children()) == 3
    assert app._filter_buttons["all"].cget("bg") == BLUE
