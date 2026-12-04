$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
. "$Root\tools\build_common.ps1"
$Generator = if ($env:URANIUM_CMAKE_GENERATOR) { $env:URANIUM_CMAKE_GENERATOR } else { 'Visual Studio 18 2026' }
$Build = "$Root\build\cpp\obj"
Invoke-Native cmake @('-S', "$Root\cpp", '-B', $Build, '-G', $Generator, '-A', 'x64')
Invoke-Native cmake @('--build', $Build, '--config', 'Release', '--parallel')
Write-Host "[cpp] $Root\build\cpp\lib\uranium_cpp.dll"
