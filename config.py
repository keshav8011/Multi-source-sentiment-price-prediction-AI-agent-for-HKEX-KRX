from dataclasses import dataclass


@dataclass(frozen=True)
class Asset:
    ticker: str
    exchange: str  # "HKEX" or "KRX"
    name: str
    code: str      # Local code used by Naver/LIHKG
    keywords: tuple[str, ...]


ASSETS: list[Asset] = [
    # Hong Kong (HKEX / Hang Seng) — 5 assets
    Asset("0700.HK", "HKEX", "Tencent Holdings", "0700", ("Tencent", "0700", "700.HK", "騰訊", "$0700")),
    Asset("9988.HK", "HKEX", "Alibaba Group", "9988", ("Alibaba", "9988", "9988.HK", "阿里", "$9988")),
    Asset("3690.HK", "HKEX", "Meituan", "3690", ("Meituan", "3690", "3690.HK", "美團", "$3690")),
    Asset("1810.HK", "HKEX", "Xiaomi Corp", "1810", ("Xiaomi", "1810", "1810.HK", "小米", "$1810")),
    Asset("0005.HK", "HKEX", "HSBC Holdings", "0005", ("HSBC", "0005", "0005.HK", "匯豐", "$0005")),
    # South Korea (KRX / KOSPI) — 5 assets
    Asset("005930.KS", "KRX", "Samsung Electronics", "005930", ("Samsung", "005930", "삼성전자", "$005930")),
    Asset("000660.KS", "KRX", "SK Hynix", "000660", ("SK Hynix", "000660", "SK하이닉스", "$000660")),
    Asset("035420.KS", "KRX", "NAVER", "035420", ("NAVER", "035420", "네이버", "$035420")),
    Asset("005380.KS", "KRX", "Hyundai Motor", "005380", ("Hyundai", "005380", "현대차", "$005380")),
    Asset("035720.KS", "KRX", "Kakao", "035720", ("Kakao", "035720", "카카오", "$035720")),
]

# Verified Apify Store Actor IDs (override via env vars if needed)
APIFY_ACTORS = {
    "lihkg": "claude_code_reviewer/lihkg-scraper-en",          # HKEX source 1: LIHKG
    "naver": "hgservices/naver-stock-discussion-scraper",      # KRX source 1: Naver Finance 종목토론실
    "telegram": "tri_angle/telegram-scraper",                  # HKEX & KRX source 2: Telegram channels
}

# Verified live public Telegram channels (override via HK_TELEGRAM_CHANNELS / KR_TELEGRAM_CHANNELS in .env)
TELEGRAM_CHANNELS = {
    "HKEX": ["hangseng", "bloomberg", "investing", "financialjuice"],
    "KRX": ["naverfinance", "samsung_electronics", "bloomberg", "investing", "financialjuice"],
}

SENTIMENT_DAYS_BACK = 10   # Assignment requirement: last 10 days of social & news data
PRICE_DAYS_BACK = 180      # ~120 trading days for indicators, S/R levels & OOS validation
NEWS_RESULTS_PER_ASSET = 8
