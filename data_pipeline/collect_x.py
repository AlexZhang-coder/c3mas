# -*- coding: utf-8 -*-
"""
X (Twitter) API v2 Full-Archive Search 采集脚本
------------------------------------------------------------------
按市场逐个采集,自动分页 + 速率限制退避 + 实时去重 + 落原始 JSONL。

依赖:
    pip install requests --break-system-packages

用法:
    export X_BEARER_TOKEN="你的Bearer Token"
    python collect_x.py --market TH --target 8000
    python collect_x.py --market all --target 8000     # 一次跑完五个市场

输出:
    raw/<MARKET>.jsonl   —— 每行一条推文的完整 JSON(含 author、geo)
    raw/<MARKET>_ids.txt —— 该市场所有 tweet ID(用于论文公开的可复现物料)

注意:
- Full-Archive Search 端点需要 Pro / Enterprise / 学术权限。
- 免费/Basic 档没有该端点权限,请改用 recent search(只能近 7 天),并相应修改论文时间窗。
"""

import os
import sys
import json
import time
import argparse
import requests

from queries import build_query, MARKETS, START_TIME, END_TIME

# Full-Archive Search 端点(需 Pro+ 权限)。若只有 recent 权限改成 /tweets/search/recent
SEARCH_URL = "https://api.twitter.com/2/tweets/search/all"

BEARER = os.environ.get("X_BEARER_TOKEN", "")

# 每条推文和作者要取的字段
PARAMS_BASE = {
    "max_results": 500,  # Full-Archive 单页上限 500(recent 上限 100)
    "tweet.fields": "created_at,lang,public_metrics,geo,possibly_sensitive,conversation_id,referenced_tweets",
    "expansions": "author_id,geo.place_id",
    "user.fields": "location,verified,public_metrics",
    "place.fields": "country_code,country,full_name,geo",
}


def _headers():
    if not BEARER:
        sys.exit("错误:未设置环境变量 X_BEARER_TOKEN")
    return {"Authorization": f"Bearer {BEARER}"}


def _request_with_backoff(params):
    """带 429 速率限制退避的请求。"""
    while True:
        resp = requests.get(SEARCH_URL, headers=_headers(), params=params, timeout=60)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429:
            reset = int(resp.headers.get("x-rate-limit-reset", time.time() + 60))
            wait = max(reset - int(time.time()), 5) + 2
            print(f"  [429] 触发速率限制,等待 {wait}s ...")
            time.sleep(wait)
            continue
        # 其它错误:打印并短暂重试一次,连续失败则抛出
        print(f"  [HTTP {resp.status_code}] {resp.text[:300]}")
        if resp.status_code in (500, 502, 503):
            time.sleep(10)
            continue
        resp.raise_for_status()


def collect_market(code, target, outdir):
    query = build_query(code)
    print(f"\n===== 市场 {code} | 目标 {target} 条 =====")
    print(f"query(len={len(query)}): {query}\n")

    os.makedirs(outdir, exist_ok=True)
    raw_path = os.path.join(outdir, f"{code}.jsonl")
    ids_path = os.path.join(outdir, f"{code}_ids.txt")

    seen_ids = set()
    collected = 0
    next_token = None

    with open(raw_path, "w", encoding="utf-8") as fraw, \
         open(ids_path, "w", encoding="utf-8") as fids:

        while collected < target:
            params = dict(PARAMS_BASE)
            params["query"] = query
            params["start_time"] = START_TIME
            params["end_time"] = END_TIME
            if next_token:
                params["next_token"] = next_token

            data = _request_with_backoff(params)
            tweets = data.get("data", [])
            includes = data.get("includes", {})

            # 建作者/地点索引,便于把 location/country 拼回每条推文
            users = {u["id"]: u for u in includes.get("users", [])}
            places = {p["id"]: p for p in includes.get("places", [])}

            for tw in tweets:
                tid = tw["id"]
                if tid in seen_ids:  # 实时去重
                    continue
                seen_ids.add(tid)

                # 拼上作者信息
                au = users.get(tw.get("author_id"), {})
                tw["_author_username"] = au.get("username")
                tw["_author_location"] = au.get("location")
                # 拼上地理国家码
                pid = (tw.get("geo") or {}).get("place_id")
                if pid and pid in places:
                    tw["_place_country"] = places[pid].get("country_code")

                tw["_market"] = code
                fraw.write(json.dumps(tw, ensure_ascii=False) + "\n")
                fids.write(tid + "\n")
                collected += 1

            print(f"  已采集 {collected} 条 (本页 {len(tweets)})")

            next_token = data.get("meta", {}).get("next_token")
            if not next_token:
                print("  已到结果末尾,该市场采集结束。")
                break

            time.sleep(1.1)  # 温和限速,避免打满配额

    print(f"[{code}] 完成:{collected} 条 -> {raw_path}")
    return collected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="all",
                    help="市场代码 JP/BR/GB/DE/TH,或 all")
    ap.add_argument("--target", type=int, default=8000,
                    help="每市场目标原始采集量")
    ap.add_argument("--outdir", default="raw", help="原始数据输出目录")
    args = ap.parse_args()

    codes = list(MARKETS.keys()) if args.market == "all" else [args.market]
    summary = {}
    for code in codes:
        summary[code] = collect_market(code, args.target, args.outdir)

    print("\n===== 采集汇总 =====")
    for code, n in summary.items():
        print(f"  {code}: {n} 条")


if __name__ == "__main__":
    main()
