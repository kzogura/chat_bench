import json
import time
import requests
from statistics import mean

RUNS_PER_TARGET = 3
MAX_TOKENS = 256

# 投げるプロンプト一覧。name は集計表の見出しに使う。
PROMPTS = [
    {"name": "merit", "text": "日本語で、ローカルLLMのメリットを3つ説明してください。"},
    {"name": "haiku", "text": "AIをテーマにした俳句を1つ作ってください。"},
    {"name": "long", "text": "社内でローカルLLMを使う場合のメリット、デメリット、注意点を表形式で説明してください。"},
    {"name": "python", "text": "Pythonで、指定フォルダ配下の.txtファイルを再帰的に検索し、行数を集計するスクリプトを書いてください。"},]

# サーバ(エンドポイント)一覧。1サーバに複数モデルを並べられる。
# 実行対象は ENDPOINTS × models × PROMPTS の総当たり。
ENDPOINTS = [
    {
        "name": "win-ollama",
        "type": "ollama",
        "url": "http://192.168.0.90:11434",
        "models": ["qwen3.5:4b", "qwen3:14b", "qwen3.6:27b", "gemma4:12b"],
    },
    # {
    #     "name": "mac-ollama",
    #     "type": "ollama",
    #     "url": "http://192.168.0.93:11434",
    #     "models": ["qwen3.5:4b", "qwen3:14b", "qwen3.6:35b-mlx", "gemma4:12b-mlx"],
    # },
    {
        "name": "win-lmstudio",
        "type": "lmstudio",
        "url": "http://192.168.0.90:1234",
        "models": ["qwen3.5-4b", "qwen/qwen3-14b", "qwen/qwen3.6-35b-a3b", "google/gemma-4-12b-qat"],
    },
]


def benchmark_ollama(target, prompt, max_tokens=MAX_TOKENS):
    endpoint = target["url"].rstrip("/") + "/api/generate"

    payload = {
        "model": target["model"],
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": 0,
            "num_predict": max_tokens,
        },
    }

    start = time.perf_counter()
    first_token_time = None
    output = ""
    thinking = ""
    final_stats = {}

    with requests.post(endpoint, json=payload, stream=True, timeout=300) as r:
        r.raise_for_status()

        for line in r.iter_lines():
            if not line:
                continue

            data = json.loads(line.decode("utf-8"))

            # Reasoning models (e.g. qwen3) stream chain-of-thought in a separate
            # "thinking" field while "response" stays empty. Count the first token
            # of either toward TTFT so the metric is never None for these models.
            token = data.get("response", "")
            think_token = data.get("thinking", "")
            if (token or think_token) and first_token_time is None:
                first_token_time = time.perf_counter()

            output += token
            thinking += think_token

            if data.get("done"):
                final_stats = data
                break

    end = time.perf_counter()

    total_time = end - start
    ttft = None if first_token_time is None else first_token_time - start

    eval_count = final_stats.get("eval_count")
    eval_duration_ns = final_stats.get("eval_duration")

    tokens_per_sec = None
    if eval_count and eval_duration_ns:
        tokens_per_sec = eval_count / (eval_duration_ns / 1_000_000_000)

    return {
        "name": target["name"],
        "type": "ollama",
        "model": target["model"],
        "ttft_sec": ttft,
        "total_sec": total_time,
        "chars": len(output),
        "thinking_chars": len(thinking),
        "chars_per_sec": len(output) / total_time if total_time > 0 else None,
        "eval_count": eval_count,
        "tokens_per_sec": tokens_per_sec,
        "output_sample": (output or thinking)[:80].replace("\n", " "),
    }


def benchmark_lmstudio(target, prompt, max_tokens=MAX_TOKENS):
    endpoint = target["url"].rstrip("/") + "/v1/chat/completions"

    payload = {
        "model": target["model"],
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        # 最終チャンクに usage(completion_tokens 等)を載せてもらう。
        "stream_options": {"include_usage": True},
    }

    start = time.perf_counter()
    first_token_time = None
    output = ""
    usage = None

    with requests.post(endpoint, json=payload, stream=True, timeout=300) as r:
        r.raise_for_status()

        for raw_line in r.iter_lines():
            if not raw_line:
                continue

            line = raw_line.decode("utf-8")

            if not line.startswith("data: "):
                continue

            data_text = line[len("data: "):].strip()

            if data_text == "[DONE]":
                break

            data = json.loads(data_text)

            # usage 専用チャンクは choices が空で届くことがある。
            if data.get("usage"):
                usage = data["usage"]

            choices = data.get("choices") or []
            if not choices:
                continue

            delta = choices[0].get("delta", {})
            token = delta.get("content", "")

            if token and first_token_time is None:
                first_token_time = time.perf_counter()

            output += token

    end = time.perf_counter()

    total_time = end - start
    ttft = None if first_token_time is None else first_token_time - start

    # 生成フェーズ(初トークン→終了)のスループット。ollama の eval レートと揃える。
    eval_count = usage.get("completion_tokens") if usage else None
    gen_time = end - first_token_time if first_token_time is not None else total_time
    tokens_per_sec = None
    if eval_count and gen_time and gen_time > 0:
        tokens_per_sec = eval_count / gen_time

    return {
        "name": target["name"],
        "type": "lmstudio",
        "model": target["model"],
        "ttft_sec": ttft,
        "total_sec": total_time,
        "chars": len(output),
        "chars_per_sec": len(output) / total_time if total_time > 0 else None,
        "eval_count": eval_count,
        "tokens_per_sec": tokens_per_sec,
        "output_sample": output[:80].replace("\n", " "),
    }


def fmt(value, spec):
    """Format a number with `spec`, or return 'n/a' if value is None."""
    return "n/a" if value is None else format(value, spec)


def run_once(target, prompt):
    if target["type"] == "ollama":
        return benchmark_ollama(target, prompt)
    elif target["type"] == "lmstudio":
        return benchmark_lmstudio(target, prompt)
    else:
        raise ValueError(f"Unknown target type: {target['type']}")


def avg_or_none(results, key):
    values = [r[key] for r in results if r[key] is not None]
    return mean(values) if values else None


def run_combo(target, prompt):
    """1つの (endpoint, model, prompt) について複数回ベンチを取り、平均を返す。"""
    results = []
    for i in range(RUNS_PER_TARGET):
        try:
            result = run_once(target, prompt["text"])
            results.append(result)
            print(
                f"  [{prompt['name']}] run {i+1}: "
                f"ttft={fmt(result['ttft_sec'], '.3f')}s, "
                f"total={fmt(result['total_sec'], '.3f')}s, "
                f"chars/s={fmt(result['chars_per_sec'], '.1f')}, "
                f"tokens/s={fmt(result['tokens_per_sec'], '.1f')}"
            )
        except Exception as e:
            print(f"  [{prompt['name']}] run {i+1} failed: {e}")

    if not results:
        return None

    return {
        "endpoint": target["endpoint"],
        "type": target["type"],
        "model": target["model"],
        "prompt": prompt["name"],
        "avg_ttft_sec": avg_or_none(results, "ttft_sec"),
        "avg_total_sec": avg_or_none(results, "total_sec"),
        "avg_chars_per_sec": avg_or_none(results, "chars_per_sec"),
        "avg_tokens_per_sec": avg_or_none(results, "tokens_per_sec"),
    }


def main():
    all_results = []

    # endpoint × model × prompt の総当たり。
    for endpoint in ENDPOINTS:
        for model in endpoint["models"]:
            target = {
                "endpoint": endpoint["name"],
                "type": endpoint["type"],
                "url": endpoint["url"],
                "model": model,
                "name": f"{endpoint['name']}/{model}",
            }
            print(f"\n=== {target['name']} ===")

            # (endpoint, model) ごとに1回ウォームアップ(モデルのロードを温める)
            if not PROMPTS:
                continue
            try:
                warmup = run_once(target, PROMPTS[0]["text"])
                print(f"warmup total={warmup['total_sec']:.2f}s")
            except Exception as e:
                print(f"warmup failed: {e}")
                continue

            for prompt in PROMPTS:
                summary = run_combo(target, prompt)
                if summary:
                    all_results.append(summary)

    print("\n\n=== SUMMARY ===")
    print(
        f"{'endpoint':14s} {'model':14s} {'prompt':10s} {'type':9s} "
        f"{'ttft':>9s} {'total':>9s} {'chars/s':>9s} {'tok/s':>8s}"
    )
    for r in all_results:
        print(
            f"{r['endpoint']:14s} {r['model']:14s} {r['prompt']:10s} {r['type']:9s} "
            f"{fmt(r['avg_ttft_sec'], '.3f'):>9s} "
            f"{fmt(r['avg_total_sec'], '.3f'):>9s} "
            f"{fmt(r['avg_chars_per_sec'], '.1f'):>9s} "
            f"{fmt(r['avg_tokens_per_sec'], '.1f'):>8s}"
        )


if __name__ == "__main__":
    main()

