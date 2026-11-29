$ErrorActionPreference = 'Stop'

$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
. "$Root\tools\build_common.ps1"
$TP = Join-Path $Root 'third_party'
$Tree = if ($env:URANIUM_OPENBW_TREE) { $env:URANIUM_OPENBW_TREE } else { $TP }
New-Item -ItemType Directory -Force $Tree | Out-Null
$Tree = (Resolve-Path -LiteralPath $Tree).ProviderPath
$Generator = if ($env:URANIUM_CMAKE_GENERATOR) { $env:URANIUM_CMAKE_GENERATOR } else { 'Visual Studio 18 2026' }

Get-PinnedGit "$Tree\openbw" (Get-Pin openbw_url) (Get-Pin openbw_commit)
Get-PinnedGit "$Tree\bwapi" (Get-Pin bwapi_url) (Get-Pin bwapi_commit)
Get-ChildItem "$TP\patches\0*-openbw-*.patch" | Sort-Object Name | ForEach-Object { Add-GitPatch "$Tree\openbw" $_.FullName '[build]' }
Get-ChildItem "$TP\patches\0*-bwapi-*.patch" | Sort-Object Name | ForEach-Object { Add-GitPatch "$Tree\bwapi" $_.FullName '[build]' }

$OpenbwDir = "$Tree\openbw" -replace '\\', '/'
Invoke-Native cmake @('-S', "$Tree\bwapi", '-B', "$Tree\bwapi\build", '-G', $Generator, '-A', 'x64',
    "-DOPENBW_DIR=$OpenbwDir", '-DOPENBW_ENABLE_UI=0', '-DCMAKE_POLICY_VERSION_MINIMUM=3.5',
    '-DCMAKE_CXX_FLAGS=/FIcstdint /EHsc')
Invoke-Native cmake @('--build', "$Tree\bwapi\build", '--config', 'Release', '--parallel')

Write-Host '[build] done:'
Get-ChildItem "$Tree\bwapi\build" -Recurse -Include BWAPILauncher.exe, *.dll, BWAPILIB.lib |
    ForEach-Object { Write-Host "  $($_.FullName)" }
