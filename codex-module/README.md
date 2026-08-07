# DeepSeek-V4-Flash-0731 Codex module

DeepSeek-V4-Flash-0731をMLXで直接ロードし、Codexから接続するための最小モジュールです。
推論にLM Studioは使いません。LM Studioアプリ、LM Studio APIサーバー、`lms load`は起動しません。

今回だけ`lms get`をモデルファイルのダウンロード手段として使用しています。ダウンロード完了後は、専用Python/MLXプロセスが保存済みファイルを直接読み込みます。

## セットアップ

```bash
cd codex-module
./setup.sh
```

`MODEL_PATH`は、正式版MLXモデルのディレクトリを指定します。このMac Studioでは、ダウンロード済みモデルを次の永続パスから直接読み込みます。

```bash
export MODEL_PATH="/Volumes/Storage SSD/LMStudioModels/Vontra/DeepSeek-V4-Flash-0731-MXFP4-MLX"
```

別の保存先を使う場合だけ、この値を実際のモデルディレクトリへ変更してください。

## 起動

```bash
./launch.sh
```

完全な起動例：

```bash
cd "/Volumes/Storage SSD/Repos/tkstack/repos/deepseek-v4-flash-macstudio/codex-module"
export MODEL_PATH="/Volumes/Storage SSD/LMStudioModels/Vontra/DeepSeek-V4-Flash-0731-MXFP4-MLX"
./launch.sh
```

APIは`http://127.0.0.1:7777/v1`で待ち受けます。Codex側はResponses API providerとして、次の設定を使います。

```toml
model = "deepseek-v4-flash-0731-mlx"
model_provider = "deepseek_v4_mlx"
model_reasoning_effort = "max"

[model_providers.deepseek_v4_mlx]
name = "DeepSeek V4 Flash 0731 MLX"
base_url = "http://127.0.0.1:7777/v1"
wire_api = "responses"
```

サーバーはCodex向けに、クエリ文字列付きの`GET /v1/models`、Codexモデルメタデータ、および`response.completed`までのResponses API SSEを返します。通常のOpenAI互換クライアント向けには`POST /v1/chat/completions`と非ストリーミングの`POST /v1/responses`も利用できます。

モデルは1プロセスだけ起動します。コンテキストを変更する場合も、既存プロセスを停止してから再起動してください。

## Codex起動

モデルのロード完了後、別ターミナルで起動します。

```bash
codex --profile deepseek_v4_0731_mlx
```

非対話で疎通確認する場合：

```bash
codex exec --profile deepseek_v4_0731_mlx --json "1+1は？ 答えだけ返して"
```

正常時は`agent_message`として`2`が返り、最後に`turn.completed`が出力されます。

## 回帰テスト

推論モデルをロードせず、レスポンス解析とCodex互換レスポンスを検証できます。

```bash
cd codex-module
python3 -m unittest discover -s tests -v
python3 -m py_compile server.py response_utils.py encoding_dsv4.py
```

## mactop

通常のTUI表示：

```bash
mactop
```

2秒間隔で更新：

```bash
mactop --interval 2000
```

推論サーバーのPIDだけを監視：

```bash
mactop --pid "$(pgrep -f 'codex-module/server.py' | head -1)"
```

ファン制御はハードウェア状態を書き換えるため、通常運用では`--fan-control`を付けません。

## 停止

推論サーバーを起動したターミナルで`Ctrl+C`を押します。停止後、次でモデルプロセスが残っていないことを確認します。

```bash
pgrep -fl 'codex-module/server.py' || true
```
