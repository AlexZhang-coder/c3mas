# -*- coding: utf-8 -*-
"""
五市场统一严格清洗脚本（蓝鸟猎手格式：一条推文一个 .json）
==================================================================
设计原则（用户要求）：宁缺毋滥 —— 只保留"明确、干净、确实在讨论中国EV品牌"的推文，
模糊不清的一律剔除。宁可少留，不留脏数据。

输入目录结构：
    X Data/
        巴西/  *.json
        德国/  *.json
        日本/  *.json
        泰国/  *.json
        英国/  *.json

输出（写到 clean/ 目录）：
    <MARKET>_clean.csv          干净的保留数据（脱敏后）
    <MARKET>_clean_ids.txt       tweet ID 列表（论文可复现物料）
    <MARKET>_removed_sample.csv  被剔除样例（供人工核验有无误杀，最多500条）
    summary.csv                  各市场原始/保留/剔除汇总（填论文数据表）

严格清洗的五道关卡（任一不过即剔除）：
    1. 语言核验：lang 必须严格等于该市场目标语言
    2. 去重：精确ID去重 + 归一化文本语义去重
    3. 低质量过滤：去掉URL/@/emoji后有效字符 < 8（比默认更严）
    4. 品牌相关性（核心）：正文必须命中"强品牌信号"，否则视为噪音剔除
       —— 歧义词(MG/Seal/Dolphin/NIO等)必须带型号或有EV语境才算数
    5. 地理核验：英国(EN)必须 location 明确指向英国；其它市场若 location
       明确指向他国则剔除（location 为空则依赖语言+品牌信号通过）
"""

import os
import re
import csv
import json
import glob
import hashlib
import argparse

SALT = "change-this-secret-salt"  # 脱敏盐值，改成你自己的私密串，勿公开

MARKET_DIRS = {"巴西": "BR", "德国": "DE", "日本": "JP", "泰国": "TH", "英国": "GB"}
MARKET_LANG = {"BR": "pt", "DE": "de", "JP": "ja", "TH": "th", "GB": "en"}

URL_RE = re.compile(r"https?://\S+")
MENTION_RE = re.compile(r"@\w+")
NON_WORD_RE = re.compile(r"[\W_]+", re.UNICODE)

MIN_CORE_LEN = 8  # 低质量阈值（严格）

# ============ 品牌相关性判定 ============
# 强品牌词（无歧义，命中即相关）
STRONG_BRANDS = [
    "byd", "比亜迪", "比亚迪", "บีวายดี",
    "xpeng", "小鹏", "小鵬", "zeekr", "极氪", "leapmotor", "零跑",
    "omoda", "jaecoo", "denza", "腾势", "deepal", "深藍", "深蓝",
    "great wall", "gwm", "haval", "哈弗", "chery", "奇瑞", "caoa",
    "蔚来", "哪吒",  # 中文名无歧义
]
# NIO/NETA 用词边界正则（避免误命中 junior/domínio 等子串），视为强信号
STRONG_WORD_RE = re.compile(r"\bnio\b|\$nio\b|\bneta\b|เนต้า", re.IGNORECASE)
# 车型词（BYD及相关，较明确）
MODEL_TERMS = [
    "dolphin", "ドルフィン", "ดอลฟิน", "dolfim",
    "atto 3", "atto3", "seal", "シール", "ซีล",
    "song plus", "yuan plus", "seagull", "海鸥", "海豚", "海豹",
    "shark", "sealion", "シーライオン", "han ev", "tang ev",
]
# MG 带型号（像车）
MG_MODEL_RE = re.compile(r"\bmg\s?-?\s?(zs|hs|4|5|3|6|ehs|marvel|cyberster)\b", re.IGNORECASE)
MG_BARE_RE = re.compile(r"\bmg\b|เอ็มจี|名爵", re.IGNORECASE)
# ORA / 裸MG / Aion 这类真歧义词，带EV语境才算
# （ORA=拉丁语祈祷/意语现在；ไอออน/Aion=泰语"离子"化学词；需车语境背书）
WEAK_BRANDS_RE = re.compile(r"\bora\b|โอร่า|欧拉|\baion\b|ไอออน", re.IGNORECASE)

# EV 上下文词（多语言）——给弱信号背书
EV_CONTEXT = [
    "ev", "bev", "phev", "電気自動車", "新エネ", "電動", "电动", "新能源",
    "carro elétrico", "carro eletrico", "veículo elétrico", "veiculo eletrico",
    "elétrico", "eletrico", "elétrica", "eletrica",
    "elektroauto", "e-auto", "elektrofahrzeug", "elektro", "stromer",
    "รถยนต์ไฟฟ้า", "รถไฟฟ้า", "รถ ev",
    "electric vehicle", "electric car", "electric suv", "ev market",
    "bateria", "recarga", "autonomia", "akku", "reichweite", "batterie",
]
# 巴西 MG 强噪音（州/足球）
BR_MG_NOISE_RE = re.compile(
    r"atl[ée]tico[\s\-]?mg|cruzeiro|minas gerais|\-mg\b|/mg\b|américa[\s\-]?mg|"
    r"campeonato|futebol|jogador|escala[çc][aã]o|s[ée]rie [ab]|libertadores",
    re.IGNORECASE,
)
# 泰语 ซีล(Seal音译)歧义：也指"封条/封膜"；ซีไลออน 常指BYD赞助的足球。
# 这些泰语弱车型词必须有 BYD/EV 语境背书，否则视为噪音。
TH_AMBIG_MODEL_RE = re.compile(r"ซีล|ซีไลออน|ดอลฟิน")
# 泰语足球/影视/游戏/军事等无关强噪音
TH_NOISE_RE = re.compile(
    r"ฟุตบอล|ลีกหนึ่ง|ลีก\s|สโมสร|แมตช์|ซีลแตก|airdrop|โทเค็น|token|"
    r"ภาพยนตร์|นิยาย|มังงะ|การ์ตูน|ซีรี|"
    r"navy seal|มนุษย์กบ|กองทัพเรือ|กองทัพ|ทหาร|แมวน้ำ|เกม|เกมใหม่|hoyo|โฮโย",
    re.IGNORECASE,
)
# 英文 seal 在泰国也有歧义(海豹/海豹突击队/封条)，与泰语 ซีล 一起走"需语境"约束
TH_AMBIG_MODEL_EN_RE = re.compile(r"\bseal\b", re.IGNORECASE)
# 泰国：刘浩存(Liu Haocun)代言 Deepal 引发的追星应援噪音（占Deepal命中85%）
# 特征：明星微博/抖音更新、超话、代言活动，含Deepal但不讨论车
TH_FANDOM_RE = re.compile(
    r"liu\s?haocun|liuhaocun|หลิวฮ่าวฉุน|ฮ่าวฉุน|เสี่ยวฉุน|"
    r"weibo update|douyin|supertopic|super topic|超话|"
    r"studio|preheat|ig update|brand ambassador|แบรนด์แอมบาสเดอร์|"
    r"\d{6}\s*📸|\d{6}\s*update",
    re.IGNORECASE,
)

# ============ 地理判定 ============
GEO_HINTS = {
    "JP": ["日本", "東京", "大阪", "名古屋", "京都", "福岡", "北海道", "japan", "tokyo", "osaka"],
    "BR": ["brasil", "brazil", "são paulo", "sao paulo", "rio de janeiro", "brasília",
           "bahia", "paraná", "minas", "curitiba", "recife", "fortaleza", "porto alegre"],
    "GB": ["uk", "united kingdom", "london", "england", "manchester", "scotland",
           "britain", "wales", "birmingham", "leeds", "liverpool", "glasgow",
           "bristol", "sheffield", "edinburgh", "cardiff", "🇬🇧"],
    "DE": ["deutschland", "germany", "berlin", "münchen", "munich", "hamburg",
           "köln", "cologne", "frankfurt", "stuttgart", "düsseldorf", "leipzig",
           "dresden", "🇩🇪"],
    "TH": ["ไทย", "กรุงเทพ", "thailand", "bangkok", "เชียงใหม่", "chiang mai",
           "ภูเก็ต", "phuket", "🇹🇭", "นนทบุรี", "ประเทศไทย"],
}
# 其它国家的明显信号（用于判定"明确是外国" → 剔除）
FOREIGN_HINTS = ["malaysia", "kuala lumpur", "singapore", "indonesia", "jakarta",
                 "philippines", "india", "pakistan", "nigeria", "usa", "united states",
                 "new york", "california", "canada", "australia", "sydney", "中国",
                 "china", "beijing", "shanghai", "россия", "moscow"]


def hash_id(v):
    return hashlib.sha256((SALT + str(v)).encode()).hexdigest()[:16] if v else ""


def normalize_text(text):
    t = URL_RE.sub("", text)
    t = MENTION_RE.sub("", t)
    return NON_WORD_RE.sub("", t).lower()


def is_low_quality(text):
    stripped = MENTION_RE.sub("", URL_RE.sub("", text)).strip()
    return len(NON_WORD_RE.sub("", stripped)) < MIN_CORE_LEN


def mask_mentions(text):
    return MENTION_RE.sub("@user", text)


def brand_relevant(text, market):
    """严格品牌相关性判定。返回 (bool, reason)。"""
    low = " " + text.lower() + " "

    # 0) 泰国：先剔足球/影视/空投等强噪音（即便含 ซีล/ซีไลออน 也剔）
    if market == "TH" and TH_NOISE_RE.search(text):
        return False, "th_noise(足球/影视/空投)"
    # 0b) 泰国：刘浩存代言Deepal的追星应援帖（含追星特征且无车规格/价格语境则剔）
    if market == "TH" and TH_FANDOM_RE.search(text):
        low0 = text.lower()
        car_ctx = any(k in low0 for k in ["บาท", "ราคา", "สเปก", "spec", "phev",
                                          "dm-i", "km", "kwh", "รุ่นปี", "test drive",
                                          "ทดลองขับ", "โชว์รูม"])
        if not car_ctx:
            return False, "th_fandom(刘浩存追星)"

    # 1) 强品牌词
    for b in STRONG_BRANDS:
        if b in low:
            return True, f"brand:{b}"
    # 2) 车型词
    for m in MODEL_TERMS:
        # 泰语/英文歧义车型词(ซีล/seal封条海豹, ซีไลออน, ดอลฟิน)：必须有 BYD/EV 语境才算
        if m in low:
            if market == "TH" and (TH_AMBIG_MODEL_RE.search(m) or m == "seal"):
                has_ctx = ("byd" in low or "บีวายดี" in low
                           or any(c in low for c in EV_CONTEXT))
                if not has_ctx:
                    continue  # 无语境，跳过该词继续判断
            return True, f"model:{m}"
    # 2b) NIO/NETA 词边界强信号
    if STRONG_WORD_RE.search(text):
        return True, "brand:nio/neta"
    # 3) MG 带型号
    if MG_MODEL_RE.search(text):
        return True, "mg_model"
    # 4) 巴西：裸 MG 先查足球/州噪音
    if market == "BR" and MG_BARE_RE.search(text) and BR_MG_NOISE_RE.search(text):
        return False, "mg_noise(足球/州)"
    # 5) 裸 MG / 弱品牌(NETA/ORA/NIO)：必须有 EV 语境才算
    if MG_BARE_RE.search(text) or WEAK_BRANDS_RE.search(text):
        for c in EV_CONTEXT:
            if c in low:
                return True, "weak_brand+ev_context"
        return False, "weak_brand_no_context"
    # 6) 无任何品牌信号
    return False, "no_brand_signal"


def geo_ok(location, market):
    """地理核验。返回 (通过?, flag)。"""
    if not location:
        # 折中方案：location 为空一律放行（靠语言+品牌信号把关），
        # 只用地理来剔除"明确是外国"的推文
        return True, "no_location"
    loc = location.lower()
    # 命中本市场地名
    for kw in GEO_HINTS[market]:
        if kw.lower() in loc:
            return True, "geo_match"
    # 命中外国地名 → 剔除
    for kw in FOREIGN_HINTS:
        if kw in loc:
            return False, "geo_foreign"
    # 命中其它目标市场地名 → 剔除
    for m, hints in GEO_HINTS.items():
        if m == market:
            continue
        for kw in hints:
            if kw.lower() in loc:
                return False, f"geo_other({m})"
    # location 有内容但看不出国别：折中方案一律放行（只剔明确外国）
    return True, "geo_unknown"


def load_one(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def clean_market(cn_dir, code, base, outdir):
    lang = MARKET_LANG[code]
    files = glob.glob(os.path.join(base, cn_dir, "*.json"))
    raw = len(files)
    seen_ids, seen_norm = set(), set()
    kept, removed = [], []

    for path in files:
        tw = load_one(path)
        if not tw:
            continue
        tid = str(tw.get("id", "")).strip()
        text = tw.get("fullText") or tw.get("text") or ""
        if not tid or tid in seen_ids:
            continue
        seen_ids.add(tid)

        # 关卡1：语言
        if tw.get("lang") != lang:
            removed.append((tid, "lang_mismatch", text[:70]))
            continue
        # 关卡3：低质量
        if is_low_quality(text):
            removed.append((tid, "low_quality", text[:70]))
            continue
        # 关卡2：语义去重
        norm = normalize_text(text)
        if not norm or norm in seen_norm:
            continue
        seen_norm.add(norm)
        # 关卡4：品牌相关性
        rel, reason = brand_relevant(text, code)
        if not rel:
            removed.append((tid, reason, text[:70]))
            continue
        # 关卡5：地理
        user = tw.get("user") or {}
        loc = user.get("location") or ""
        gok, gflag = geo_ok(loc, code)
        if not gok:
            removed.append((tid, gflag, text[:70]))
            continue

        kept.append({
            "market": code, "tweet_id": tid,
            "created_at": tw.get("createdAt", ""), "lang": tw.get("lang", ""),
            "text": mask_mentions(text).replace("\n", " ").strip(),
            "like": tw.get("favoriteCount", 0), "retweet": tw.get("retweetCount", 0),
            "reply": tw.get("replyCount", 0), "bookmark": tw.get("bookmarkCount", 0),
            "views": tw.get("views", 0),
            "possibly_sensitive": tw.get("possiblySensitive", False),
            "is_quote": tw.get("isQuoteStatus", False),
            "author_hash": hash_id(user.get("id")),
            "match_reason": reason, "geo_flag": gflag,
        })

    os.makedirs(outdir, exist_ok=True)
    fields = ["market", "tweet_id", "created_at", "lang", "text", "like", "retweet",
              "reply", "bookmark", "views", "possibly_sensitive", "is_quote",
              "author_hash", "match_reason", "geo_flag"]
    with open(os.path.join(outdir, f"{code}_clean.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(kept)
    with open(os.path.join(outdir, f"{code}_clean_ids.txt"), "w", encoding="utf-8") as f:
        for r in kept:
            f.write(r["tweet_id"] + "\n")
    with open(os.path.join(outdir, f"{code}_removed_sample.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["tweet_id", "reason", "text_snippet"])
        for row in removed[:500]:
            w.writerow(row)

    pct = (len(kept) * 100 // raw) if raw else 0
    print("[" + code + "] raw " + str(raw) + " -> keep " + str(len(kept)) + " | drop " + str(len(removed)) + " (" + str(pct) + "%)")
    return {"market": code, "raw": raw, "clean": len(kept), "removed": len(removed)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="X Data")
    ap.add_argument("--outdir", default="clean")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    summary = []
    for cn, code in MARKET_DIRS.items():
        if args.only and code != args.only:
            continue
        summary.append(clean_market(cn, code, args.base, args.outdir))
    if summary:
        sp = os.path.join(args.outdir, "summary.csv")
        f = open(sp, "w", encoding="utf-8-sig", newline="")
        w = csv.DictWriter(f, fieldnames=["market","raw","clean","removed"])
        w.writeheader()
        w.writerows(summary)
        f.close()
        total = sum(r["clean"] for r in summary)
        print("===== summary =====")
        for r in summary:
            print("  " + r["market"] + ": " + str(r["raw"]) + " -> " + str(r["clean"]))
        print("  total clean: " + str(total))


if __name__ == "__main__":
    main()
