# DeepSeek-V4-Flash-0731 Codex module

DeepSeek-V4-Flash-0731をMLXで直接ロードし、ローカルCodexから利用するモジュールです。推論にLM Studioアプリ、LM Studio API、`lms load`は使いません。`lms get`でダウンロード済みのモデルファイルだけを読み込みます。

## 起動コマンド一覧

初回だけ：

```bash
cd "/Volumes/Storage SSD/Repos/tkstack/repos/deepseek-v4-flash-macstudio/codex-module" && ./setup.sh
```

手動起動（サーバー用ターミナル）：

```bash
cd "/Volumes/Storage SSD/Repos/tkstack/repos/deepseek-v4-flash-macstudio/codex-module" && MODEL_PATH="/Volumes/Storage SSD/LMStudioModels/Vontra/DeepSeek-V4-Flash-0731-MXFP4-MLX" ./launch.sh
```

状態確認：

```bash
curl -fsS http://127.0.0.1:7777/health | jq .
```

対話Codex：

```bash
codex --profile deepseek_v4_0731_mlx -C "/Volumes/Storage SSD/Repos/tkstack/repos/deepseek-v4-flash-macstudio"
```

1ショット（Git管理内）：

```bash
codex exec --profile deepseek_v4_0731_mlx -C "/path/to/project" --json "実装内容"
```

1ショット（Git管理外の成果物ディレクトリ）：

```bash
codex exec --profile deepseek_v4_0731_mlx -C "/path/to/artifacts" --skip-git-repo-check --json "実装内容"
```

自動起動の導入と操作：

```bash
cd "/Volumes/Storage SSD/Repos/tkstack/repos/deepseek-v4-flash-macstudio/codex-module"
python3 launch_agent.py install
python3 launch_agent.py status
python3 launch_agent.py restart
python3 launch_agent.py stop
```

手動起動の停止はサーバー用ターミナルで`Ctrl+C`です。コマンド内のパスは途中で改行しません。

## 詳細手順

### 1. 初回セットアップ

```bash
cd "/Volumes/Storage SSD/Repos/tkstack/repos/deepseek-v4-flash-macstudio/codex-module"
./setup.sh
```

### 2. 推論サーバー起動

```bash
cd "/Volumes/Storage SSD/Repos/tkstack/repos/deepseek-v4-flash-macstudio/codex-module"
export MODEL_PATH="/Volumes/Storage SSD/LMStudioModels/Vontra/DeepSeek-V4-Flash-0731-MXFP4-MLX"
./launch.sh
```

次の表示が出れば起動完了です。

```text
model loaded; API listening on http://127.0.0.1:7777/v1 queue_capacity=2
```

別ターミナルから状態を確認できます。

```bash
curl -fsS http://127.0.0.1:7777/health | jq .
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "busy": false,
  "queue_depth": 0,
  "queue_capacity": 2
}
```

### 3. Codex起動

コマンドはパスの途中で改行せず、1行で実行します。

```bash
codex --profile deepseek_v4_0731_mlx -C "/Volumes/Storage SSD/Repos/tkstack/repos/deepseek-v4-flash-macstudio"
```

非対話テスト：

```bash
codex exec --profile deepseek_v4_0731_mlx -C "/Volumes/Storage SSD/Repos/tkstack/repos/deepseek-v4-flash-macstudio" --json "1+1は？ 答えだけ返して"
```

正常時は`agent_message`として`2`が返り、最後に`turn.completed`が出力されます。

## 動作構成

- API：`http://127.0.0.1:7777/v1`
- HTTP接続：スレッドで並列受付
- MLX推論：専用worker threadで1件ずつ直列実行
- モデル：1プロセス、1回だけロード
- 既定キュー：実行中1件＋待機2件
- 対応API：`GET /v1/models`、`POST /v1/responses`、`POST /v1/chat/completions`
- Codex Responses API：`response.completed`までのSSEに対応

モデルロードと推論は同じworker threadで行います。これはMLXのGPU streamがthreadに紐づくためです。プロセス間ロックもモデルロード前に取得するため、誤ってサーバーを二重起動しても約160GBのモデルを重複ロードしません。

複数のCodexプロセスは同じサーバーと同じモデルを参照します。先行リクエストの実行中も`/health`と`/v1/models`は応答し、後続推論はキューで待機します。

## キュー設定

必要な場合だけ、サーバー起動前に環境変数を変更します。

```bash
export MAX_PENDING_REQUESTS=2
export QUEUE_WAIT_TIMEOUT=300
export MAX_REQUEST_BYTES=16777216
export MODEL_LOAD_TIMEOUT=600
export MAX_TOKENS=16384
./launch.sh
```

| 状態 | HTTP応答 |
|---|---|
| 待機枠あり | キューへ追加し、順番に推論 |
| キュー満杯 | `429 server_busy`、`Retry-After: 1` |
| 待機時間超過 | `504 queue_timeout` |
| 本文が16MiB超 | `413 invalid_request_error` |

真の同時推論は行いません。同時推論はメモリ増加とMLX不安定化の可能性があるためです。

`MAX_TOKENS`はChat APIの`max_tokens`とResponses APIの`max_output_tokens`の上限です。未指定時もこの値を使います。Codexから大きな単一ファイルを生成する場合、4,096ではtool callが途中切断されるため、既定値は16,384です。

## Codexプロファイル

```toml
model = "deepseek-v4-flash-0731-mlx"
model_provider = "deepseek_v4_mlx"
model_reasoning_effort = "max"

[model_providers.deepseek_v4_mlx]
name = "DeepSeek V4 Flash 0731 MLX"
base_url = "http://127.0.0.1:7777/v1"
wire_api = "responses"
```

## macOSログイン時の自動起動

RAMDISKのtask worktreeではなく、永続的なprimary checkoutへ変更を反映し、`venv`をセットアップしてからインストールします。

```bash
cd "/Volumes/Storage SSD/Repos/tkstack/repos/deepseek-v4-flash-macstudio/codex-module"
python3 launch_agent.py install
```

インストール先：

```text
~/Library/LaunchAgents/com.takahirome.deepseek-v4-flash-mlx.plist
```

`install`はLaunch Agentを登録・起動し、`/health`が最大180秒以内に成功することまで確認します。

```bash
python3 launch_agent.py status
python3 launch_agent.py stop
python3 launch_agent.py start
python3 launch_agent.py restart
python3 launch_agent.py uninstall
```

ログ：

```text
~/Library/Logs/com.takahirome.deepseek-v4-flash-mlx.out.log
~/Library/Logs/com.takahirome.deepseek-v4-flash-mlx.err.log
```

## 監視

```bash
mactop --interval 2000
```

推論サーバーだけを監視：

```bash
mactop --pid "$(pgrep -f 'codex-module/server.py' | head -1)"
```

通常運用ではハードウェア状態を変更する`--fan-control`を付けません。

## テスト

モデルをロードせずに、レスポンス解析、並列HTTP受付、直列推論、429/504、Launch Agent、重複ロード防止を検証できます。

```bash
cd codex-module
python3 -W error::ResourceWarning -m unittest discover -s tests -v
python3 -m py_compile server.py api_server.py inference_queue.py launch_agent.py process_lock.py response_utils.py encoding_dsv4.py
zsh -n setup.sh launch.sh
```

## 実機検証

- 2つのCodexプロセスを同時実行し、先行1件＋待機1件として直列推論されることを確認
- 待機中も`/health`は`busy=true`、`queue_depth=1`で応答
- 実測生成速度：24.66 tok/s、25.44 tok/s
- 実測ピークメモリ：163.24GB（モデルは1回だけロード）
- Codex Responses APIのfunction call、function call output、SSEを確認

### 大きなheredocを繰り返す場合

DeepSeekがshell tool call内で長いheredocを自己終了し、不完全なファイルを繰り返し上書きする場合があります。これはHTTPキューや出力上限ではなくモデルのtool-use挙動です。まず`MAX_TOKENS=16384`を確認し、それでも同じ位置で止まる場合は、生成指示でファイルを複数の小さなpatchに分けるか、生成後に構文検証と人間または別エージェントのレビューを行ってください。

## 停止

手動起動ではサーバーターミナルで`Ctrl+C`を押します。Launch Agentの場合は次を使います。

```bash
python3 launch_agent.py stop
```

停止確認：

```bash
pgrep -fl 'codex-module/server.py' || true
```
