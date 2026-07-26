# -*- coding: utf-8 -*-
"""
五市场 × 多品牌 X(Twitter) API v2 Full-Archive 查询词表
------------------------------------------------------------------
设计原则:
1. 每个市场一条本地化查询式:品牌/车型词(本地写法) + EV 主题词(本地语言) + 语言/地理过滤 + 统一排除项。
2. 品牌以 BYD 为主,叠加其他中国 NEV 出海品牌,按市场聚合(不区分品牌)。
3. 时间窗与论文一致:2025-10-01 ~ 2026-03-31(需 Full-Archive 权限)。
4. 排除转推/抽奖/招聘/股票噪音,减少后续清洗负担。

注意:
- X API v2 单条 query 长度上限:Pro=512 字符,Enterprise 更高。若超限就拆分成多条子查询分别跑再合并。
- lang: 只做语言过滤;place_country: 做地理过滤(带地理标签的推文较少,英国市场尤其要靠它)。
"""

# 时间窗(论文口径,UTC)
START_TIME = "2025-10-01T00:00:00Z"
END_TIME   = "2026-03-31T23:59:59Z"

# 统一排除项(各市场通用)
COMMON_EXCLUDE = "-is:retweet -is:nullcast -giveaway -sorteio -lottery"

# 每市场的品牌/车型关键词(本地写法) + EV 主题词
# 品牌:BYD 为主;MG=名爵, GWM/Ora=长城, Chery/Omoda/Jaecoo=奇瑞, XPeng=小鹏,
#       NIO=蔚来, Zeekr=极氪, Leapmotor=零跑, NETA=哪吒, MG 在欧洲/泰国很强
MARKETS = {
    "JP": {  # 日本
        "lang": "ja",
        "geo": None,  # 日语基本等于日本市场,不强制地理
        "brand": '(BYD OR 比亜迪 OR ドルフィン OR "ATTO 3" OR シール OR シーライオン OR MG OR "MG4" OR 蔚来 OR NIO OR 小鵬 OR XPeng OR ORA OR オムダ OR Omoda)',
        "topic": '(EV OR 電気自動車 OR 新エネ車 OR 新エネルギー車 OR BEV)',
    },
    "BR": {  # 巴西
        "lang": "pt",
        "geo": "BR",  # 葡语也含葡萄牙,用地理收紧到巴西
        "brand": '(BYD OR Dolphin OR Seal OR "Song Plus" OR "King" OR "Yuan Plus" OR MG OR "MG4" OR "MG3" OR GWM OR Haval OR Ora OR Chery OR Omoda OR Jaecoo OR Zeekr OR Leapmotor)',
        "topic": '(EV OR "carro elétrico" OR "carro eletrico" OR "veículo elétrico" OR "veiculo eletrico" OR eletrico)',
    },
    "GB": {  # 英国(难点:英语全球通用,必须地理过滤)
        "lang": "en",
        "geo": "GB",
        "brand": '(BYD OR Dolphin OR Seal OR "Atto 3" OR "Dolphin Surf" OR MG OR "MG4" OR "MG ZS" OR GWM OR Ora OR "Omoda 5" OR XPeng OR "Leapmotor T03" OR Zeekr)',
        "topic": '(EV OR "electric vehicle" OR "electric car" OR "electric SUV")',
    },
    "DE": {  # 德国
        "lang": "de",
        "geo": "DE",
        "brand": '(BYD OR Dolphin OR Seal OR "Atto 3" OR MG OR "MG4" OR "MG5" OR GWM OR Ora OR "Omoda 5" OR XPeng OR Zeekr OR Leapmotor OR NIO)',
        "topic": '(EV OR Elektroauto OR E-Auto OR Elektrofahrzeug OR Elektromobilität OR Stromer)',
    },
    "TH": {  # 泰国(BYD 在泰国实际销量大,加本地写法 + MG 在泰国极强)
        "lang": "th",
        "geo": "TH",
        "brand": '(BYD OR บีวายดี OR ดอลฟิน OR "ATTO 3" OR ซีล OR "Seal" OR MG OR "MG4" OR "MG ZS" OR เอ็มจี OR GWM OR Ora OR โอร่า OR "Omoda" OR NETA OR เนต้า OR Deepal OR Changan)',
        "topic": '(EV OR "รถยนต์ไฟฟ้า" OR "รถไฟฟ้า" OR "รถ EV" OR BEV)',
    },
}


def build_query(market_code):
    """拼装某个市场的完整 query 字符串。"""
    m = MARKETS[market_code]
    parts = [m["brand"], m["topic"], f"lang:{m['lang']}"]
    if m.get("geo"):
        parts.append(f"place_country:{m['geo']}")
    parts.append(COMMON_EXCLUDE)
    return " ".join(parts)


if __name__ == "__main__":
    for code in MARKETS:
        q = build_query(code)
        print(f"\n[{code}]  (len={len(q)})")
        print(q)
