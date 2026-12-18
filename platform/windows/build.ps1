# Run from the repository root with the staged helper, runtime and open data.
$ErrorActionPreference = 'Stop'
Set-Location "$PSScriptRoot/../.."
$compiler = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
& $compiler /nologo /target:winexe /platform:x64 /optimize+ /codepage:65001 /out:payload\Trailtype.exe /r:System.Windows.Forms.dll /r:System.Drawing.dll platform\windows\Brain.cs platform\windows\Checks.cs platform\windows\Trailtype.cs
if ($LASTEXITCODE) { throw 'Editor compilation failed' }

$sha = '061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a'
if (!(Test-Path payload/llm.gguf)) {
    $url = 'https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf'
    curl.exe --fail --location --silent --show-error --retry 3 --connect-timeout 30 --max-time 480 -o payload/llm.gguf $url
    if ($LASTEXITCODE) { throw 'Model download failed' }
}
if ((Get-FileHash payload/llm.gguf).Hash -ne $sha) { throw 'Model checksum mismatch' }
Write-Host 'Qwen3 1.7B Q8 verified'
& "$PSScriptRoot/live/test.ps1" -OutDir "$PWD/payload" -Data "$PWD/payload" -Helper "$PWD/payload/trailtype-brain.exe"
python scripts/check_windows_helper.py payload payload
if ($LASTEXITCODE) { throw 'Helper process checks failed' }
$inno = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (!(Test-Path $inno)) {
    choco install innosetup -y --no-progress
    if ($LASTEXITCODE) { throw 'Inno Setup unavailable' }
}
& $inno /Qp platform/windows/setup.iss
if ($LASTEXITCODE) { throw 'Setup compilation failed' }

function Invoke-Verified([string]$file, [string]$arguments) {
    $proc = Start-Process -FilePath $file -ArgumentList $arguments -WindowStyle Hidden -PassThru
    if (!$proc.WaitForExit(240000)) { $proc.Kill(); throw "Timeout running $file" }
    if ($proc.ExitCode -ne 0) { throw "$file failed with exit code $($proc.ExitCode)" }
    Write-Host "Passed $file"
}
$setup = (Resolve-Path dist/Trailtype-Setup-x64.exe).Path
$target = Join-Path $env:RUNNER_TEMP 'Trailtype setup check'
Invoke-Verified $setup ('/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR="' + $target + '"')
if ((Get-FileHash "$target/llm.gguf").Hash -ne $sha) { throw 'Installed model damaged' }
Invoke-Verified "$target/Trailtype.exe" '--self-test'
Invoke-Verified "$target/TrailtypeLive.exe" '--self-test'
Invoke-Verified "$target/unins000.exe" '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART'
if (Test-Path "$target/Trailtype.exe") { throw 'Uninstall left the editor behind' }
if (Test-Path "$target/TrailtypeLive.exe") { throw 'Uninstall left the live app behind' }
$hash = (Get-FileHash $setup).Hash.ToLowerInvariant()
"$hash  Trailtype-Setup-x64.exe" | Tee-Object -FilePath dist/SHA256SUMS.txt
Copy-Item platform/windows/ABOUT.txt dist/
