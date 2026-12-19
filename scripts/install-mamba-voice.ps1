# Build a Windows desktop application using the project's pinned Electron.
# The UI is packaged. The multi-GB models and Python environment stay local.
param([switch]$BuildOnly)

$ErrorActionPreference = "Stop"
function Get-MambaFileDigest([string]$filePath) {
  $sha = [Security.Cryptography.SHA256]::Create()
  $stream = [IO.File]::OpenRead($filePath)
  try { [BitConverter]::ToString($sha.ComputeHash($stream)) }
  finally { $stream.Dispose(); $sha.Dispose() }
}
$root = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $root "node_modules\electron\dist"
$output = Join-Path $root "release\Mamba Voice"
$exe = Join-Path $output "Mamba Voice.exe"
$bundle = Join-Path $output "resources\app"
$icon = "apps\desktop\assets\voiceagent.ico"
$files = @(
  $icon,
  "docs\live\engineering\qwen-chain.html",
  "docs\live\engineering\qwen-chain-operators.svg",
  "evaluation\end_to_end\cu_evidence.cjs"
)
foreach ($name in "main.cjs","preload.cjs","index.html","renderer.js","activity.js","audio.js","style.css",
    "controller.cjs","frames.cjs","asr.cjs","asr.py","vision.cjs","map.cjs","smoke.cjs",
    "desktop.cjs","windows.cjs","windows.py","tools.cjs","session.cjs","CalculatorDisplay.cs") {
  $files += "apps\computer-use\$name"
}
foreach ($file in $files + @("node_modules\electron\dist\electron.exe", ".venv\Scripts\python.exe")) {
  if (!(Test-Path -LiteralPath (Join-Path $root $file) -PathType Leaf)) { throw "Required file missing: $file" }
}
if (Get-Process -Name "Mamba Voice" -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe }) {
  throw "Close Mamba Voice before updating it."
}
[IO.Directory]::CreateDirectory($bundle) | Out-Null
foreach ($file in Get-ChildItem -LiteralPath $runtime -File) {
  $to = if ($file.Name -eq "electron.exe") { $exe } else { Join-Path $output $file.Name }
  # A recently closed executable can still be mapped briefly by Windows.
  if ((Test-Path -LiteralPath $to) -and
      (Get-MambaFileDigest $to) -eq (Get-MambaFileDigest $file.FullName)) { continue }
  Copy-Item -LiteralPath $file.FullName -Destination $to -Force
}
$locales = Join-Path $output "locales"
[IO.Directory]::CreateDirectory($locales) | Out-Null
Get-ChildItem -LiteralPath (Join-Path $runtime "locales") -File | Copy-Item -Destination $locales -Force
foreach ($file in $files) {
  $to = Join-Path $bundle $file
  [IO.Directory]::CreateDirectory((Split-Path -Parent $to)) | Out-Null
  Copy-Item -LiteralPath (Join-Path $root $file) -Destination $to -Force
  if ((Get-MambaFileDigest $to) -ne (Get-MambaFileDigest (Join-Path $root $file))) {
    throw "Bundle verification failed: $file"
  }
}
$version = (Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $root "package.json") | ConvertFrom-Json).version
@{ name = "mamba-voice"; productName = "Mamba Voice"; main = "apps/computer-use/main.cjs"; version = $version } |
  ConvertTo-Json | Set-Content -LiteralPath (Join-Path $bundle "package.json") -Encoding Ascii
Write-Output $exe
if ($BuildOnly) { return }

$shell = New-Object -ComObject WScript.Shell
foreach ($location in "DesktopDirectory", "Programs") {
  $path = Join-Path ([Environment]::GetFolderPath($location)) "Mamba Voice.lnk"
  $link = $shell.CreateShortcut($path)
  if ((Test-Path -LiteralPath $path) -and $link.TargetPath -ne $exe) {
    throw "A different application already uses $path"
  }
  $link.TargetPath = $exe
  $link.Arguments = ""
  $link.WorkingDirectory = $output
  $link.IconLocation = (Join-Path $bundle $icon) + ",0"
  $link.Description = "Mamba Voice - Local voice control"
  $link.Save()
  if ($shell.CreateShortcut($path).TargetPath -ne $exe) { throw "Invalid shortcut: $path" }
  Write-Output $path
}
