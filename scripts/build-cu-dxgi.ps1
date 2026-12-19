# Build only the CU05 lab worker, outside the installed application.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Visual Studio C++ tools missing' }
& (Join-Path $vs 'Common7\Tools\Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$dir = Join-Path $root 'outputs\research\CU05\bin'
[IO.Directory]::CreateDirectory($dir) | Out-Null
Push-Location -LiteralPath $dir
try {
  & cl.exe /nologo /EHsc /std:c++17 /O2 /utf-8 (Join-Path $root 'evaluation\end_to_end\cu_dxgi.cpp') /link dxgi.lib d3d11.lib d3dcompiler.lib user32.lib
  if ($LASTEXITCODE) { throw 'CU05 DXGI build failed' }
} finally { Pop-Location }
