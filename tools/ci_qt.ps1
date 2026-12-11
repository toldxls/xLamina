# Qt's base archive for MSVC 2022 (Core, Gui, Widgets, Network: about 40 MB), from the Qt download server, into
# one folder to use as QT_DIR. For the build check on GitHub (.github\workflows\build.yml); a PC with Qt
# installed does not need it.
#
#   powershell -File tools\ci_qt.ps1 -Dest C:\qt
#
# The archive is checked against the SHA-256 below. For another Qt version, give -Version and that version's
# -ArchiveSha256 (the script prints the SHA-256 it found when the two differ).
param(
    [string]$Version = "6.11.3",
    [string]$ArchiveSha256 = "68be61b613b963daf206834fdcc57dd3b84baff3082e50679e5846ca4a7a8b86",
    [Parameter(Mandatory = $true)][string]$Dest
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$n = $Version -replace "\.", ""
$base = "https://download.qt.io/online/qtsdkrepository/windows_x86/desktop/qt6_$n/qt6_${n}_msvc2022_64"
$pkg = "qt.qt6.$n.win64_msvc2022_64"
$work = Join-Path ([IO.Path]::GetTempPath()) ("qt_parts_" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force $work, $Dest | Out-Null

# the server's list names the archive (its name carries the date of Qt's build)
$list = Join-Path $work "Updates.xml"
Invoke-WebRequest "$base/Updates.xml" -OutFile $list -UseBasicParsing
$xml = [xml](Get-Content $list -Raw)
$p = $xml.Updates.PackageUpdate | Where-Object { $_.Name -eq $pkg }
if (-not $p) { throw "Qt $Version has no package named $pkg" }
$name = ($p.DownloadableArchives -split ",\s*") | Where-Object { $_ -like "qtbase-*" } | Select-Object -First 1
if (-not $name) { throw "$pkg lists no qtbase archive" }

$file = Join-Path $work "qtbase.7z"
Invoke-WebRequest "$base/$pkg/$($p.Version)$name" -OutFile $file -UseBasicParsing
$got = (Get-FileHash $file -Algorithm SHA256).Hash.ToLower()
if ($got -ne $ArchiveSha256.ToLower()) { throw "$($p.Version)$name has SHA-256 $got, not the expected $ArchiveSha256" }

# the archive holds bin, include, lib, plugins ... as an installed Qt has them; Windows' own tar reads 7z
$z = (Get-Command 7z.exe -ErrorAction SilentlyContinue).Source
if (-not $z -and (Test-Path "$env:ProgramFiles\7-Zip\7z.exe")) { $z = "$env:ProgramFiles\7-Zip\7z.exe" }
if ($z) { & $z x $file "-o$Dest" -y | Out-Null }
else { & "$env:SystemRoot\System32\tar.exe" -xf $file -C $Dest }
if ($LASTEXITCODE -ne 0) { throw "unpacking $name failed" }
if (-not (Test-Path (Join-Path $Dest "lib\cmake\Qt6\Qt6Config.cmake"))) { throw "no Qt in $Dest after unpacking" }
$mb = (Get-Item $file).Length / 1MB
Remove-Item $work -Recurse -Force
Write-Host ("Qt {0} ({1}, {2:N0} MB) is in {3}" -f $Version, $p.Version, $mb, $Dest)
