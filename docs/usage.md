# fanuc-ls-converter

将现场旧系统（`R-2000iB/210F`）导出的 FANUC `.LS` 笛卡尔程序保格式反算为关节角 `.LS`，并同步生成新系统（`R-2000iC/125L`）笛卡尔 `.LS`，需要时还可在本地离线直出二进制 `.TP`。

## 快速开始

```bash
uv sync
uv run fanuc-ls-converter verify
uv run fanuc-ls-converter convert SAMPLE.LS -o out
uv run fanuc-ls-converter convert SAMPLE.LS --emit-tp -o out
uv run fanuc-ls-converter convert export_dir -r -o out_batch
uv run fanuc-ls-gui
```

## 图形界面（现场 Win10）

`uv run fanuc-ls-gui` 启动原生 `tkinter` 桌面工具（窗口标题 `FANUC 210F -> 125L 程序转换工具`），零额外第三方 GUI 依赖，采用渐进式披露的极简现场界面：

- 首屏仅展示源程序选择、「自动修正超限点」「包含子文件夹」两个核心开关及「开始转换」主按钮，低频参数全部收入「更多设置」折叠层：默认输出 `125L .LS + .TP`（可取消勾选「同时编译为 .TP（默认输出 LS + TP）」改为仅输出 125L LS），并含输出目录、「写出 CSV/JSON 报告」、「保脉冲减速比换算(210F->125L)」、可选 `.rgx` 配置文件与「TP 严格校验」开关；机型 / 链路覆盖（源机型、目标机型、外部导轨方向、d4/d6 连杆覆盖、UFRAME/UTOOL）仅在右上角切到「工程师工具」后展开。
- 转换完成后按结果分层披露：全部正常通过时仅展示绿色结论卡与「打开输出文件夹」快捷操作（文件清单默认收起，按需点开）；存在超限自动修正、提醒或失败时自动展开 5 列精简清单（可按全部、失败、需留意、通过快速筛选），无需理解专业术语即可判断能否上机。
- 工程师可随时点击「查看技术日志」展开底部暗色日志抽屉，或点击右上角「工程师工具」解锁全部 10 列误差数据、「单点正逆解速算」与「模型精度自检」页签。

含三个页签：

- 「LS 批量/单文件转换」：选择 `.LS` 文件或程序目录、自动推导输出目录，固定输出 `125L` 笛卡尔 `.LS`，默认并编译 `.TP`（不输出旧机型关节角 `.LS`），可选递归子目录，工程师模式下可覆盖机型、连杆与 UFRAME/UTOOL，后台线程转换并实时显示进度条、文件汇总表与告警日志；转换中不阻塞界面，转换期间可复制日志。
- 「单点正逆解速算」：笛卡尔 -> 关节角与 125L 坐标（预填实测示例点），以及关节角 -> 210F/125L 正解对比，方便在现场示教器旁随时核对。
- 「模型精度自检」：首次切到本页自动运行 `verify_benchmark()`，展示 12 组 210F 实测点、4 组 125L 仿真点与 8 组新真机 125L 实测点完整校验结果。

支持把 `.LS` 文件或目录直接拖到 `.exe` 图标上启动并自动预填输入/输出路径；命令行 `uv run fanuc-ls-gui --self-test` 可静默自检 GUI 依赖与转换链路。

### 打包 Win10 单文件 exe

在项目根执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_exe.ps1
```

脚本把 `PYINSTALLER_CONFIG_DIR` 指向项目内 `build\pyi_cache`（不依赖系统 AppData），并生成唯一产物：

- `dist\FANUC-LS-Converter.exe`：单文件版，通过 `--runtime-tmpdir .` 在 `.exe` 同级目录解压临时 `_MEI*` 文件（需所在目录可写，退出后自动删除），完全不依赖系统 `%TEMP%`，可直接拷贝到现场电脑双击运行；构建前会自动清理遗留的 `dist\FANUC-LS-Converter-portable\` 目录，保证 `dist\` 下仅保留该单文件 exe。

产物为无控制台窗口（`--windowed`）GUI 程序，构建时统一通过 `--icon` 嵌入自定义 `.ico` 应用图标（Windows 资源管理器 / 桌面图标生效），并通过 `--add-data` 将 `assets/app_icon.ico` 与 `assets/app_icon.png` 打包进程序资源目录供窗口与横幅使用；同时通过 `--collect-submodules` 将 `fanuc_ls2tp` 子模块一并打包，产物无需 ROBOGUIDE 即可离线输出 `.TP`；脚本构建完成后自动清理生成的 `*.spec`。`build/`、`dist/` 与 `*.spec` 已在 `.gitignore` 中忽略。

## 目录地图

| 路径 | 说明 |
| --- | --- |
| `src/fanuc_ls_converter/` | `kinematics.py` 解析正逆运动学；`ls_io.py` 保格式解析与 GP1 改写；`converter.py` 单文件/批量转换与报告；`cli.py` 命令行入口；`gui.py` tkinter 桌面界面；`validation_data.py` 基准点校验 |
| `tests/` | `test_kinematics.py` 运动学单测、`test_ls_io.py` 格式单测、`test_converter_and_cli.py` 端到端与现场回归、`test_gui.py` GUI 与进度回调单测 |
| `scripts/` | `run_gui.py` PyInstaller 顶层入口；`build_exe.ps1` 一键构建 Win10 单文件 exe |
| `pyproject.toml` | 包定义、依赖（`numpy`、`fanuc-ls2tp`）与命令入口 `fanuc-ls-converter` / `fanuc-ls-convert` / `fanuc-ls-gui` |

## 机型参数

| 机型 | a1 (mm) | a2 (mm) | a3 (mm) | d4 (mm) | d6 (mm) |
| --- | --- | --- | --- | --- | --- |
| `210F`（R-2000iB/210F） | 312 | 1075 | 225 | 1280 | 235 |
| `125L`（R-2000iC/125L） | 312 | 1075 | 225 | 1730 | 215 |

`d6` 相差 20 mm 是两机型官方腕心到法兰距离之差，属机型固有参数差异（此前与 `165F` 对比时曾误疑为法兰垫片厚度）。

## 常用选项与输出

输出按 `joint/`（旧机型关节角版）与 `125l/`（新机型笛卡尔版）分目录写入，启用 `.TP` 编译时再增加 `tp/` 子目录，文件名与 `/PROG` 程序名保持原样（FANUC 程序名 ≤ 8 字符）；同时输出 `conversion_report.json` 与 UTF-8-SIG 编码的 `conversion_report.csv`，CSV 报告追加 `TP输出`、`TP编译状态` 两列。

| 选项 | 说明 |
| --- | --- |
| `--only both\|joint\|cart` | 选择输出内容，默认 `both` |
| `--uframe X,Y,Z,W,P,R` | 用户坐标系（`--utool` 为工具坐标系） |
| `--target-d6` | 覆盖目标机型 `d6`（mm），另有 `--source-d4/--source-d6/--target-d4` |
| `--convert-existing-joint` | 新机型版也将原有关节点转为笛卡尔点 |
| `--preserve-pulses` / `--no-preserve-pulses` | 默认开启 210F->125L 保脉冲换算；纯同关节角模式用 `--no-preserve-pulses` |
| `--auto-repair-limits` / `--no-auto-repair-limits` | 默认开启目标机型 L1 无损解绕/导轨补偿与 L2 保姿态微调自动修正超限点；关闭用 `--no-auto-repair-limits` |
| `--rail-sign` | 外部导轨方向符号（默认 `+1.0`），按需设为 `-1.0` 反向补偿 |
| `--rail-limits LO,HI` | 外部导轨安全行程上下限（默认 `-50,3450` mm），收紧在控制柜软限位内侧，防止两端机械限位触发 `SRVO-023` |
| `--emit-tp` / `--no-emit-tp` | 转换后经 `fanuc_ls2tp` 离线编译输出 `.TP`（命令行默认关闭，GUI「直接编译 .TP」默认开启） |
| `--tp-out` | 单文件模式 `.TP` 输出路径，默认写入输出目录 `tp/` 子目录 |
| `--rgx` | 可选 ROBOGUIDE `.rgx` 配置文件，缺省使用内置 125L+GP3 配置 |
| `--tp-strict` | 严格校验程序名长度与 GP3 限位，超限则中止该文件 `.TP` 编译 |
| `--sync-filename` | 同步 `FILE_NAME` 属性为 `/PROG` 程序名 |
| `-r` / `--recursive` | 目录模式递归子目录；非 TP 的 `.ls` 日志自动跳过并记入 `skipped_files` |

## 保脉冲减速比与轴耦合换算（默认开启）

210F 升级到 125L 后各轴减速比与轴耦合系数不同，同一物理关节角对应的电机编码器脉冲数也不同。默认开启保脉冲模式，按两者 `sysvars.sv` 的 `$INTERACTION`（rad/pulse）矩阵与 `$AXS_COUPLE`（J3-J2 耦合）换算目标机型关节角：

- 换算矩阵 `T = (C_125L @ M_125L) @ inv(C_210F @ M_210F)`，笛卡尔点先用 210F 逆解得到源关节角（用于下一点奇异点连续性），再经 `T` 得到 125L 关节角并正解回代校验。
- 原有 `J` 关节点同样按 `T` 折算并改写为目标机型关节角，同时核查 125L 软限位。
- 现场 `sysvars.sv` 核验：新旧矩阵对角比值即各轴减速比变化；`sysmast.sv` 的 `$SPC_COUNT` 与 `$MOSIGN`（J2 与其余轴方向相反）确认符号一致；升级前后 `$MASTER_COUN` 差值为 0 脉冲，换算无需附加零位偏移。
- 现场 8 组新真机 125L 实测点已纳入 `verify_benchmark()`，与 210F/125L 原有基准点一并校验。
- 125L 的 J2 软限位为 `[-60, 76]`，折算后源关节角较高的点可能超出 `J2=76°`（或 J4 ±360°）并产生软限位告警，点位仍保留输出供现场确认，不会直接失败。
- 若只需沿用原关节角（不做脉冲折算），使用 `--no-preserve-pulses`，或在 GUI 取消勾选「保脉冲减速比换算(210F→125L)」。

## 约束与现场注意

- 默认 `UF=0 / UT=0`，程序中使用非零用户系且未传 `--uframe` 时会给出告警并按 `UF0` 处理。
- 未触发 `L1_RAIL` 导轨无损补偿时，`GP3:` 独立外轴组原样保留。
- 关节版中若程序含 `L`/`C` 指令引用点位会给出告警，需确认目标控制器行为，或优先使用 `125L` 笛卡尔版。
- 现场若缺少 `R796`（ASCII Program Loader）选件，可直接启用 `--emit-tp`（命令行）或 GUI「直接编译 .TP」由 `fanuc_ls2tp` 离线生成 `.TP` 后再导入真机，无需依赖 ROBOGUIDE。
- 直线段 `L` 的奇异点、中段软限位与腕轴解绕防线详见[直线段安全与插补说明](./linear-segment-safety.md)。
