# 登録したタスクを削除する。録音・文字起こし・議事録のファイルは削除しない。
param([string]$TaskName = "kijun-minutes")
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
Write-Host "タスク '$TaskName' を削除しました。"
