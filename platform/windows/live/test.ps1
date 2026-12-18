param(
    [string]$OutDir = "$PSScriptRoot\..\..\..\target\windows",
    [string]$Data = "$env:LOCALAPPDATA\Programs\Trailtype Preview",
    [string]$Helper = "$PSScriptRoot\..\..\..\engine\target\release\trailtype-brain.exe",
    [switch]$UnitOnly
)
# Offline only. No UI, hook, SendInput, installation or download.
$ErrorActionPreference = 'Stop'
$fx = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319"
$compiler = "$fx\csc.exe"
$null = New-Item -ItemType Directory -Path $OutDir -Force
$common = @('/nologo','/platform:x64','/optimize+','/warnaserror+','/codepage:65001',
    '/r:System.Windows.Forms.dll','/r:System.Drawing.dll',
    "/r:$fx\WPF\UIAutomationClient.dll","/r:$fx\WPF\UIAutomationTypes.dll","/r:$fx\WPF\WindowsBase.dll",
    "$PSScriptRoot\..\Brain.cs","$PSScriptRoot\*.cs")
& $compiler /target:winexe "/out:$OutDir\TrailtypeLive.exe" @common
if ($LASTEXITCODE) { throw 'Live compilation failed' }
# Keep the console test runner outside the payload.
$tests = "$PSScriptRoot\..\..\..\target\windows"
$null = New-Item -ItemType Directory -Path $tests -Force
& $compiler /target:exe /main:Trailtype.Live.Tests "/out:$tests\Tests.exe" @common "$PSScriptRoot\tests\*.cs"
if ($LASTEXITCODE) { throw 'Test compilation failed' }
if ($UnitOnly) {
    & "$tests\Tests.exe"
} else {
    & "$tests\Tests.exe" (Resolve-Path $Data).Path (Resolve-Path $Helper).Path
}
if ($LASTEXITCODE) { throw "Offline tests failed ($LASTEXITCODE)" }
