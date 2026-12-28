"""@File run_gui.py
@Desc PyInstaller 单文件打包的顶层启动脚本
@Note 直接调用 gui.main 并透传命令行参数，打包入口保持极薄
"""

from fanuc_ls_converter.gui import main

if __name__ == "__main__":  # 状态：作为脚本入口执行
    raise SystemExit(main())
