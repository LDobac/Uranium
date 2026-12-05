$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
. "$Root\tools\build_common.ps1"
$Generator = if ($env:URANIUM_CMAKE_GENERATOR) { $env:URANIUM_CMAKE_GENERATOR } else { 'Visual Studio 18 2026' }
$Tree = if ($env:URANIUM_OPENBW_TREE) { $env:URANIUM_OPENBW_TREE } else { "$Root\third_party" }
if (-not (Test-Path "$Tree\bwapi\build\lib\Release\BWAPILIB.lib")) { throw 'run tools\openbw\build.ps1 first' }
Invoke-Native cmake @('-S', "$Root\bridge\openbw", '-B', "$Root\bridge\openbw\build", '-G', $Generator, '-A', 'x64', "-DBWAPI_DIR=$Tree\bwapi")
Invoke-Native cmake @('--build', "$Root\bridge\openbw\build", '--config', 'Release', '--parallel')
Write-Host "[bridge] $Root\bridge\openbw\build\Release\uranium_bridge.dll"
