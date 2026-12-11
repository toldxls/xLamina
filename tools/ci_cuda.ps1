# The parts of the CUDA toolkit that building xLamina needs (compiler, runtime, headers: about 110 MB), from the
# archives NVIDIA publishes for each release, into one folder to use as CUDA_PATH. For the build check on GitHub
# (.github\workflows\build.yml); a PC with the toolkit installed does not need it.
#
#   powershell -File tools\ci_cuda.ps1 -Dest C:\cuda
#
# The release's list of archives is checked against the SHA-256 below, and each archive against the SHA-256 that
# list gives for it. For another toolkit version, give -Version and that version's -ListSha256.
param(
    [string]$Version = "13.5.0",
    [string]$ListSha256 = "401529e951b845788177f999c0756c520c4d0db1cd4cd05c0a295e331884b596",
    [Parameter(Mandatory = $true)][string]$Dest
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$base = "https://developer.download.nvidia.com/compute/cuda/redist"
$work = Join-Path ([IO.Path]::GetTempPath()) ("cuda_parts_" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force $work, $Dest | Out-Null

$list = Join-Path $work "redistrib.json"
Invoke-WebRequest "$base/redistrib_$Version.json" -OutFile $list -UseBasicParsing
$got = (Get-FileHash $list -Algorithm SHA256).Hash.ToLower()
if ($got -ne $ListSha256.ToLower()) { throw "the list of archives for CUDA $Version has SHA-256 $got, not the expected $ListSha256" }
$parts = Get-Content $list -Raw | ConvertFrom-Json

foreach ($name in "cuda_nvcc", "libnvvm", "cuda_crt", "cuda_cudart", "cccl", "cuda_nvml_dev") {
    $a = $parts.$name.'windows-x86_64'
    if (-not $a) { throw "CUDA $Version has no part named $name for Windows" }
    $zip = Join-Path $work "$name.zip"
    Invoke-WebRequest "$base/$($a.relative_path)" -OutFile $zip -UseBasicParsing
    $got = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
    if ($got -ne $a.sha256.ToLower()) { throw "$name has SHA-256 $got, not $($a.sha256)" }
    $out = Join-Path $work $name
    Expand-Archive $zip -DestinationPath $out
    # each archive holds one folder, laid out as the toolkit is (bin, include, lib, nvvm)
    Get-ChildItem $out -Directory | ForEach-Object { Copy-Item (Join-Path $_.FullName "*") $Dest -Recurse -Force }
    Write-Host ("{0,-14} {1,-12} {2,4:N0} MB" -f $name, $parts.$name.version, ($a.size / 1MB))
}
Remove-Item $work -Recurse -Force
Write-Host "CUDA $Version parts are in $Dest"
