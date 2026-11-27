# kijun：録音から議事録を作る仕組み（個人用）

iCloud Drive の `myrec-test/inbox` に置かれた非営利プロジェクトの会議の録音を、毎日 6:00・12:00・18:00 に Windows PC で処理し、文字起こしと議事録を作る。
目的・範囲・参加者の同意の条件は [CLAUDE.md](CLAUDE.md) の1章・2章に従う（会社での会話は録音しない、音声は文字起こし完了後30日で削除する、など）。

## 1. 処理の流れとフォルダ

```
C:/Users/PC_User/iCloudDrive/myrec-test/
├── inbox/        iPhone から届いた録音（処理前）
├── processed/    文字起こしが終わった録音。30日後に削除の対象になる
├── transcripts/  文字起こし（<会議ID>.json）
└── minutes/      議事録（<会議ID>.md）。iPhone の「ファイル」アプリで読める
```

1回の実行（`uv run kijun minutes run`）で、次の順に処理する。

| 順 | 処理 | 使うもの | 失敗したときの扱い |
|---|---|---|---|
| 1 | inbox の録音を検出する。更新から10分経っていないファイルは iCloud の同期中とみなして次回に回す | — | — |
| 2 | 録音を PC のローカル（`data/work`）にコピーし、子プロセスで文字起こしと話者分離を行う | faster-whisper large-v3、pyannote（GPU） | 録音は inbox に残し、次回に再試行する。3回失敗したら自動の再試行を止める |
| 3 | 文字起こしを `transcripts/` に保存し、録音を `processed/` に移す | — | 保存後・移動前に止まった場合、次回は移動だけ行う |
| 4 | 議事録が未作成の文字起こしについて、議事録を作り `minutes/` に保存する | Ollama の Qwen（GPU、既定）または Claude API | Ollama が起動していない回は議事録だけ次回に回す（失敗回数に数えない） |
| 5 | 文字起こし完了から30日経った録音を確認する | — | 既定では一覧をログに出すだけ。`auto_purge = true` で自動削除 |

文字起こし（手順2）を別プロセスにしているのは、faster-whisper・pyannote と Qwen を同時に VRAM（12GB）に載せないため。子プロセスが終了すると GPU メモリが解放され、その後に Ollama が VRAM を使う（CLAUDE.md 4-4）。

### 議事録の内容

`minutes/<会議ID>.md` は次の節で構成する。

- 会議の情報：録音日時、長さ、話者ラベルごとの発言回数と合計時間、使ったモデル、注意事項
- 要旨、決定事項、ToDo（作業・担当・期限・根拠の発言）、議題ごとの議論、未決事項・持ち越し
- 文字起こし全文（時刻と話者ラベル付き）

決定事項・ToDo・議論の要点には、根拠になった発言の時刻と話者ラベル（例：［00:12:34 SPEAKER_01］）を付ける。LLM には次の規則を指示している（`src/kijun/minutes/prompt.py`）。

- 文字起こしに書かれていない理由・背景・結論を推測で補わない
- 担当者と期限は、発言中で明示された場合だけ書き、明示が無ければ「記録なし」と表示する
- 話者ラベル（SPEAKER_00 など）を人名に置き換えない。ラベルと人物の対応は推測させない

LLM が文字起こしに存在しない発話番号を出力した場合は、その番号を取り除き、件数を「注意」に書く。

### 録音のファイル名

- `yyyyMMdd_HHmm_<形式>_<種類>.m4a`（例：`20260920_1930_f2f_teirei.m4a`、CLAUDE.md 4-2）なら、録音日時・形式（対面/通話）・種類（定例/作業/雑談）をファイル名から読む。
- それ以外の名前（例：ボイスメモの既定名「新規録音 3.m4a」）も処理する。この場合、録音日時はファイルの更新日時から推定し、議事録にそのことを書く。
- 1回の会議が複数のファイルに分かれた場合、ファイルごとに別の議事録になる。会議を1ファイルに収めるには、録音を止めずに一時停止を使う（CLAUDE.md 4-1）。

## 2. 初回の準備（Windows PC）

PowerShell で、このリポジトリのフォルダに移動してから実行する。

| # | 作業 | 確認方法 |
|---|---|---|
| 1 | iCloud for Windows を入れ、`iCloudDrive\myrec-test` フォルダを右クリック →「常にこのデバイス上に保持する」にする | エクスプローラーで雲のアイコンが緑のチェックになる |
| 2 | Python 3.12 と uv を入れる（`winget install astral-sh.uv`） | `uv --version` |
| 3 | 依存関係を入れる：`uv sync --extra transcribe`（Claude API も使う場合は `--extra claude` も付ける） | `uv run python -c "import torch; print(torch.cuda.is_available())"` が `True` |
| 4 | 設定ファイルを作る：`copy config.example.toml config.toml`。パスが自分の環境と違えば書き換える | — |
| 5 | Hugging Face でアクセストークンを作り、`pyannote/speaker-diarization-3.1` と `pyannote/segmentation-3.0` のモデルページで利用条件に同意し、`setx HF_TOKEN <トークン>` を実行する（実行後に PowerShell を開き直す） | — |
| 6 | Ollama を入れ、`ollama pull qwen3:14b` を実行する。別のタグを使う場合は `config.toml` の `[minutes.ollama].model` を `ollama list` の表示に合わせる | — |
| 7 | 準備状況を確認する：`uv run kijun check` | すべての行が `[OK]` |
| 8 | 5分程度の録音1本で試す：`uv run kijun transcribe --audio <音声ファイル>`（inbox には触れない） | 日本語の文字起こしと `SPEAKER_00` などのラベルが表示される。処理時間を記録する |
| 9 | 録音を1本 inbox に置き、10分以上経ってから `uv run kijun minutes run` を実行する | `minutes/` に議事録ができる |
| 10 | タスクスケジューラに登録する：`powershell -ExecutionPolicy Bypass -File scripts\register_task.ps1` | `Get-ScheduledTask kijun-minutes` が表示される |

手順3で `torch.cuda.is_available()` が `False` の場合、CPU 版の torch が入っている。`pyproject.toml` の `pytorch-cu128` のインデックスが現在も有効かを https://pytorch.org/get-started/locally/ で確認し、`uv sync --extra transcribe --reinstall-package torch` を実行する。

### タスクスケジューラの設定内容

`scripts/register_task.ps1` は、タスク `kijun-minutes` を次の設定で登録する。

| 設定 | 値 | 理由 |
|---|---|---|
| 実行時刻 | 毎日 6:00、12:00、18:00（`-Times` で変更可） | ユーザーの指定 |
| スリープの解除 | 有効（WakeToRun） | スリープ中でも実行するため。Windows の電源オプションで「スリープ解除タイマーの許可」を有効にする必要がある |
| 実行し損ねた場合 | PC の起動後に1回実行する（StartWhenAvailable） | 6:00 に PC の電源が切れていた場合に備えるため |
| 前回の実行が続いている場合 | 新しい実行を始めない（IgnoreNew） | 長い録音が複数たまった回と、次の時刻の実行が重ならないようにするため |
| 実行するユーザー | ログオン中の本人のみ | iCloud for Windows の同期と Ollama の常駐は、ログオン中にしか動かないため |
| 上限時間 | 5時間 | 2時間の録音が複数本たまった場合の余裕 |

ログオンしていない時刻（PC は起動しているがサインアウトしている時刻）には実行されない。その場合は、次にログオンした後の時刻の実行で処理される。

## 3. 日常の運用

| 目的 | コマンド |
|---|---|
| 未処理の録音、未作成の議事録、失敗の記録を見る | `uv run kijun minutes status` |
| 失敗が3回に達して止まったファイルを再試行させる | `uv run kijun minutes reset-failures` |
| 議事録を作り直す（Claude API で作って比べる場合は `--provider claude`） | `uv run kijun minutes regenerate <会議ID> [--provider claude]` |
| 保存期間を過ぎた録音を確認する／削除する | `uv run kijun purge-audio` ／ `uv run kijun purge-audio --execute` |
| 定時実行の結果を見る | `data\logs\minutes.log`、または `Get-ScheduledTaskInfo kijun-minutes` の `LastTaskResult`（0 なら成功、1 なら一部失敗） |
| 定時実行をやめる | `powershell -ExecutionPolicy Bypass -File scripts\unregister_task.ps1` |

`regenerate --provider claude` を使うと、文字起こしの文面（音声ではない）が Anthropic に送られる。Claude API の費用の目安は CLAUDE.md 7章（2時間の会議で約40円）。

## 4. 主な設定項目（`config.toml`）

| 項目 | 既定値 | 変える場面 |
|---|---|---|
| `[intake].min_age_minutes` | 10 | 長い録音の iCloud 同期が10分で終わらず、途中のファイルを処理してしまう場合に増やす |
| `[transcribe].initial_prompt` | 空 | プロジェクト名や人名が誤って書き起こされる場合に、その語を並べる |
| `[diarize].num_speakers` | 0（自動推定） | 参加人数が決まっている会議で、話者の数が実際と違って分かれる場合に指定する |
| `[minutes].chunk_minutes` | 20 | ログに「num_ctx に達しています」と出る場合に 15 に下げる |
| `[minutes].provider` | `ollama` | Qwen の議事録の質が足りない場合に `claude` にする（定時実行で Claude を使う場合は `register_task.ps1 -Extras "transcribe,claude"` で登録し直し、`setx ANTHROPIC_API_KEY ...` を設定する） |
| `[retention].auto_purge` | false | 30日での削除を手動の `purge-audio --execute` ではなく自動にする場合に true にする |

## 5. 開発

```
uv run pytest
```

GPU・Ollama・Claude API に触る部分は偽の実装（`tests/fakes.py`）に差し替えてテストしている。実機でしか確認できない事項は CLAUDE.md 7章に記録している。
