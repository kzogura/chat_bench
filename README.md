# chat_bench

ローカルLLM(Ollama / LM Studio)の応答速度を計測する簡易ベンチマークツールです。
複数のサーバ・モデル・プロンプトを **総当たり** で実行し、TTFT(初トークンまでの時間)や
トークン生成速度をまとめて比較できます。

## 計測する指標

| 指標 | 意味 |
| --- | --- |
| `ttft` | Time To First Token。リクエスト送信から最初のトークンが届くまでの秒数 |
| `total` | リクエスト送信から生成完了までの総秒数 |
| `chars/s` | 出力文字数 ÷ 総時間(`response` フィールドの文字数ベース) |
| `tok/s` | 生成フェーズのトークン毎秒。Ollama は `eval_count/eval_duration`、LM Studio は `usage.completion_tokens ÷ (初トークン→終了)` |

各組み合わせは「ウォームアップ1回(モデルのロードを温める)+ 本計測 `RUNS_PER_TARGET` 回」で実行し、
本計測の平均をサマリ表に出力します。

## 必要環境

- Python 3.12 以上
- `requests`
- 計測対象として、ネットワーク到達可能な Ollama / LM Studio サーバ

## セットアップ

```bash
python -m venv .venv
source .venv/bin/activate
pip install requests
```

## 設定

[chat_bench.py](chat_bench.py) の冒頭にある定数を編集します。

```python
RUNS_PER_TARGET = 3   # 1組み合わせあたりの本計測回数
MAX_TOKENS = 256      # 1リクエストの最大生成トークン数

# 投げるプロンプト一覧。name は集計表の見出しに使う。
PROMPTS = [
    {"name": "merit", "text": "日本語で、ローカルLLMのメリットを3つ説明してください。"},
    # ... 追加できる
]

# サーバ(エンドポイント)一覧。1サーバに複数モデルを並べられる。
# 実行対象は ENDPOINTS × models × PROMPTS の総当たり。
ENDPOINTS = [
    {
        "name": "mac-ollama",
        "type": "ollama",                 # "ollama" または "lmstudio"
        "url": "http://192.168.0.93:11434",
        "models": ["qwen3:14b", "gemma4:12b-mlx"],
    },
    {
        "name": "win-lmstudio",
        "type": "lmstudio",
        "url": "http://192.168.0.90:1234",
        "models": ["qwen/qwen3-14b"],
    },
]
```

- `type` は `ollama`(`/api/generate`)と `lmstudio`(`/v1/chat/completions`)に対応。
- `models` に並べたモデルがそれぞれ全プロンプトに対して実行されます。
  実行総数 = `Σ(エンドポイントごとの models 数) × PROMPTS 数`。
- 不要なエンドポイント/モデルはコメントアウトまたは削除してください。

## 実行

```bash
python chat_bench.py
```

ログ出力に続いて、末尾にサマリ表が表示されます。ファイルに残したい場合:

```bash
python chat_bench.py | tee result.txt
```

### 出力例

```
=== mac-ollama/qwen3:14b ===
warmup total=20.45s
  [merit] run 1: ttft=0.369s, total=18.297s, chars/s=0.0, tokens/s=14.2
  ...

=== SUMMARY ===
endpoint       model          prompt     type           ttft     total   chars/s    tok/s
mac-ollama     qwen3:14b      merit      ollama        0.357    18.344       0.0     14.1
...
```

計測値が取れなかった項目は `n/a` と表示されます(クラッシュしません)。

## 注意・既知の制約

- **推論モデルの `chars/s` が 0 になることがある**
  qwen3 などの推論モデルは思考過程を `thinking` フィールドに、最終回答を `response` フィールドに
  分けてストリームします。`MAX_TOKENS` を思考だけで使い切ると `response` が空になり、
  `chars/s` が 0 になります(TTFT は `thinking` の初トークンでも計測されます)。
  最終回答まで見たい場合は `MAX_TOKENS` を増やすか、思考を無効化してください。

- **Ollama / LM Studio の `tok/s` は分母が異なる**
  Ollama はサーバ計測の純粋なデコード時間(`eval_duration`)、LM Studio はクライアント側の
  壁時計(初トークン→終了)を使います。LM Studio 側はネットワーク往復ぶん不利に出ることがあります。
  同一ホスト・同一モデル内での比較には十分実用的です。

- **`Connection refused` が出る場合**
  Ollama はデフォルトで `127.0.0.1` のみで待ち受けるため、LAN 経由だと接続拒否されます。
  サーバ側で `OLLAMA_HOST=0.0.0.0:11434` を設定してください。

- **LM Studio の `tok/s` が `n/a` になる場合**
  古い LM Studio は `stream_options.include_usage` を無視し `usage` を返さないことがあります。
  その場合 `tok/s` はフォールバックして `n/a` になります。
