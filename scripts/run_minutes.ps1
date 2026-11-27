# タスクスケジューラから呼ばれる実行用スクリプト。
# 手動で試す場合：  powershell -ExecutionPolicy Bypass -File scripts\run_minutes.ps1
param(
    # uv sync で入れる extra。Claude API を使う場合は "transcribe,claude"
    [string]$Extras = "transcribe"
)

$ErrorActionPreference = "Stop"
$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectDir

$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) {
    $candidate = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path $candidate) { $uv = $candidate } else { throw "uv が見つかりません。uv をインストールしてください。" }
}

$extraArgs = @()
foreach ($e in ($Extras -split ",")) {
    if ($e.Trim()) { $extraArgs += @("--extra", $e.Trim()) }
}

$env:PYTHONUTF8 = "1"
& $uv run @extraArgs kijun minutes run
exit $LASTEXITCODE
