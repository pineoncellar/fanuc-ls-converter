# @File build_exe.ps1
# @Desc 一键构建 Win10 单文件版 FANUC-LS-Converter exe
# @Note 在项目根目录执行，产物输出到 dist\FANUC-LS-Converter.exe
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

# 将 PyInstaller 缓存目录放到项目内，避免系统 %APPDATA% 权限受限导致构建失败
$pyiCacheDir = Join-Path $projectRoot "build\pyi_cache"
New-Item -ItemType Directory -Path $pyiCacheDir -Force | Out-Null
$env:PYINSTALLER_CONFIG_DIR = $pyiCacheDir

# 状态：定位应用图标与资源目录
$iconPath = Join-Path $projectRoot "src\fanuc_ls_converter\assets\app_icon.ico"
$assetsData = "src/fanuc_ls_converter/assets;fanuc_ls_converter/assets"
if (-not (Test-Path $iconPath)) {  # 状态：图标缺失时终止构建
    Write-Error "未找到应用图标: $iconPath"
    exit 1
}

# 状态：清理遗留的绿色目录版产物，保证 dist\ 下仅保留单文件 exe
$legacyPortableDir = Join-Path $projectRoot "dist\FANUC-LS-Converter-portable"
if (Test-Path $legacyPortableDir) { Remove-Item $legacyPortableDir -Recurse -Force }

# 单文件版：通过 "--runtime-tmpdir=." 在同级目录解压临时 _MEI*，完全不依赖系统 %TEMP%
uv run pyinstaller --noconfirm --clean --onefile --windowed "--runtime-tmpdir=." --icon "$iconPath" --add-data "$assetsData" --name FANUC-LS-Converter --paths src --collect-submodules fanuc_ls_converter --collect-submodules fanuc_ls2tp scripts/run_gui.py
if ($LASTEXITCODE -ne 0) {  # 状态：构建命令失败直接透传退出码
    exit $LASTEXITCODE
}
$specPath = Join-Path $projectRoot "FANUC-LS-Converter.spec"
if (Test-Path $specPath) { Remove-Item $specPath -Force }  # 状态：清理生成的 spec 文件

$exePath = Join-Path $projectRoot "dist\FANUC-LS-Converter.exe"
if (-not (Test-Path $exePath)) {
    Write-Error "未找到构建产物: $exePath"
    exit 1
}

# 状态：构建成功打印产物路径与体积
$sizeMb = (Get-Item $exePath).Length / 1MB
Write-Host ("构建完成(单文件版): {0} ({1:N2} MB)" -f $exePath, $sizeMb)
