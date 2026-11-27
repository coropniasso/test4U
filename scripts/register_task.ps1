# 議事録の定時処理を Windows のタスクスケジューラに登録する。
#   powershell -ExecutionPolicy Bypass -File scripts\register_task.ps1
# 時刻を変える場合：  ... -File scripts\register_task.ps1 -Times "07:00","19:00"
# Claude API を使う場合：... -File scripts\register_task.ps1 -Extras "transcribe,claude"
param(
    [string]$TaskName = "kijun-minutes",
    [string[]]$Times = @("06:00", "12:00", "18:00"),
    [string]$Extras = "transcribe",
    # 1回の実行の上限時間。長い録音が複数たまった場合に備えて長めにする。
    [int]$TimeLimitHours = 5
)

$ErrorActionPreference = "Stop"
$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Runner = Join-Path $ProjectDir "scripts\run_minutes.ps1"

if (-not (Test-Path (Join-Path $ProjectDir "config.toml"))) {
    throw "config.toml がありません。config.example.toml を config.toml に複製し、パスを確認してから再実行してください。"
}

$action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$Runner`" -Extras `"$Extras`"" `
    -WorkingDirectory $ProjectDir

$triggers = foreach ($t in $Times) { New-ScheduledTaskTrigger -Daily -At $t }

# WakeToRun：スリープ中なら解除して実行する（電源オプションで「スリープ解除タイマーの許可」が有効である必要がある）
# StartWhenAvailable：PC が起動していなかった時刻の分は、起動後に1回実行する
# MultipleInstances IgnoreNew：前回の実行が終わっていなければ新しい実行を始めない
$settings = New-ScheduledTaskSettingsSet `
    -WakeToRun `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours $TimeLimitHours)

# ログオン中のみ実行する。iCloud for Windows の同期と、Ollama の常駐はログオン中にしか動かないため。
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

Register-ScheduledTask `
    -TaskName $TaskName `
    -Description "iCloud Drive の録音を文字起こしし、議事録を作る（kijun minutes run）" `
    -Action $action -Trigger $triggers -Settings $settings -Principal $principal -Force | Out-Null

Write-Host "タスク '$TaskName' を登録しました。実行時刻: $($Times -join ', ')"
Write-Host "今すぐ1回試す場合:  Start-ScheduledTask -TaskName $TaskName"
Write-Host "結果の確認:        Get-ScheduledTaskInfo -TaskName $TaskName  （LastTaskResult が 0 なら成功）"
Write-Host "ログ:              $ProjectDir\data\logs\minutes.log"
