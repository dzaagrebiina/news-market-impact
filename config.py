"""
Central configuration for the S&P 500 news-impact study.

Everything a reader might want to tweak (dates, categories, keyword lists,
thresholds) lives here, so the analysis code in src/ never hard-codes choices.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW_NEWS_DIR = ROOT / "data" / "raw" / "nyt"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "results" / "figures"
TABLES_DIR = ROOT / "results" / "tables"

# ---------------------------------------------------------------------------
# Sample period
# ---------------------------------------------------------------------------
ANALYSIS_MONTHS = 12          # length of the analysis window ("last 12 months")
GARCH_BURNIN_YEARS = 3        # extra price history used only to estimate the volatility model

# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------
TICKER = "^GSPC"              # S&P 500 index on Yahoo Finance
FRED_SERIES = "SP500"         # fallback source (daily close only)
MARKET_TZ = "America/New_York"
MARKET_CLOSE_HOUR = 16        # 16:00 New York time

# ---------------------------------------------------------------------------
# NYT Archive API
# ---------------------------------------------------------------------------
NYT_ARCHIVE_URL = "https://api.nytimes.com/svc/archive/v1/{year}/{month}.json"
NYT_SECONDS_BETWEEN_CALLS = 12   # NYT allows ~5 requests/minute
NYT_MAX_RETRIES = 4

# Sections that almost never carry market-relevant news. Excluding them removes
# false keyword hits such as "war" in a film review.
EXCLUDED_SECTIONS = {
    "Arts", "Books", "Movies", "Theater", "Television", "Music", "Style",
    "Fashion & Style", "Food", "Travel", "Sports", "Crosswords & Games",
    "Games", "Real Estate", "T Magazine", "Magazine", "Well", "Podcasts",
    "Video", "Obituaries", "Corrections", "Opinion", "The Learning Network",
    "Parenting", "Wirecutter", "Lens", "Times Insider", "Reader Center",
    "At Home", "Awards Season", "Weddings", "Neediest Cases", "Headway",
    "Fashion", "Dining", "Great Read", "Admin", "Sunday Review",
}

# Article types that are commentary rather than news.
EXCLUDED_MATERIAL_TYPES = {
    "Op-Ed", "Editorial", "Letter", "Review", "Obituary (Obit)", "Obituary",
    "Correction", "Paid Death Notice", "Recipe", "Quote", "List", "Question",
    "Biography", "Schedule", "Text",
}

# ---------------------------------------------------------------------------
# Reverse causality guard: "market wrap" articles
# ---------------------------------------------------------------------------
# Articles such as "Stocks Tumble as ..." exist BECAUSE the market moved. Counting
# them as news would make every category look important on big days, so they are
# flagged and excluded from the category counts (switchable for robustness).
EXCLUDE_MARKET_WRAP = True
MARKET_WRAP_PATTERNS = [
    r"\bstocks?\b",
    r"\bwall street\b",
    r"\bs\s?&\s?p\s?500\b",
    r"\bs\.\s?&\s?p\.\s?500\b",
    r"\bdow jones\b",
    r"\bthe dow\b",
    r"\bnasdaq\b",
    r"\bstock market\b",
    r"\bmarkets? (?:rally|rallies|slump|slumps|tumble|tumbles|fall|falls|rise|rises|"
    r"sink|sinks|soar|soars|plunge|plunges|surge|surges|sell-?off)\b",
]
MARKET_WRAP_NYT_SUBJECTS = {"stocks and bonds"}

# ---------------------------------------------------------------------------
# News categories
# ---------------------------------------------------------------------------
# Each category is a list of regular expressions (case-insensitive, applied to
# the headline, the abstract and NYT's own subject/organisation/location tags).
# (?-i:...) switches case sensitivity back ON for acronyms like "Fed" or "AI",
# so "said" never matches "AI"; headlines are in Title Case, so "Fed Up" also
# needs an explicit negative look-ahead.
#
# Design choices worth knowing (also documented in the README):
#   * Bare "Trump"/"president" are NOT political keywords - almost every trade,
#     Fed and geopolitical story mentions them, which would turn "politics" into
#     "everything". Politics here means domestic institutions and processes.
#   * "war" excludes "trade war", "price war", "culture war", "bidding war" and
#     "talent war" via negative look-behinds.
#   * Monetary policy and macro data are separate from "business": they are the
#     classic drivers of index moves and leaving them out would bias the rest.
CATEGORIES = {
    "monetary_policy": [
        r"federal reserve", r"(?-i:\bFed\b)(?! up\b)", r"\bfomc\b", r"open market committee",
        r"\binterest rates?\b", r"\brate cuts?\b", r"\brate hikes?\b",
        r"\bcut(?:s|ting)? rates\b", r"\braise[sd]? rates\b", r"\bcentral banks?\b",
        r"monetary policy", r"\bpowell\b", r"\bfed chair", r"borrowing costs",
        r"\btreasury yields?\b", r"\bbond yields?\b", r"quantitative (?:easing|tightening)",
    ],
    "macro_data": [
        r"\binflation\b", r"consumer prices?", r"consumer price index", r"(?-i:\bCPI\b)",
        r"jobs report", r"\bunemployment\b", r"\bjobless\b", r"\bpayrolls?\b",
        r"labor market", r"job growth", r"(?-i:\bGDP\b)", r"gross domestic product",
        r"\brecession\b", r"economic (?:growth|data|slowdown|outlook)", r"retail sales",
        r"consumer spending", r"consumer (?:confidence|sentiment)", r"producer prices?",
        r"\bu\.?s\.? economy\b", r"\beconomists?\b", r"(?-i:\bPMI\b)",
        r"manufacturing (?:activity|index)", r"housing starts",
    ],
    "trade_policy": [
        r"\btariffs?\b", r"\btrade (?:war|deal|talks|agreement|deficit|policy|truce|barriers?)\b",
        r"\bimports?\b", r"\bexports?\b", r"export controls?", r"\bcustoms\b",
        r"protectionism", r"international trade", r"world trade organization",
        r"(?-i:\bWTO\b)", r"(?-i:\bUSMCA\b)", r"de minimis",
    ],
    "geopolitics": [
        r"(?<!trade )(?<!price )(?<!culture )(?<!bidding )(?<!talent )\bwars?\b",
        r"\bmilitary\b", r"\bmissiles?\b", r"\bairstrikes?\b", r"\binvasion\b",
        r"\btroops\b", r"cease-?fire", r"\bsanctions?\b", r"(?-i:\bNATO\b)",
        r"\bukrain", r"\brussia", r"\bkremlin\b", r"\bputin\b", r"\bzelensky",
        r"\bisrael", r"\bgaza\b", r"\bhamas\b", r"\bhezbollah\b", r"\biran",
        r"\btehran\b", r"\btaiwan", r"\bchina\b", r"\bchinese\b", r"\bxi jinping\b",
        r"north korea", r"\bhouthis?\b", r"red sea", r"\bvenezuela", r"\bpentagon\b",
        r"nuclear (?:talks|deal|program|weapons?)", r"\bdiplomac", r"\bgeopolitic",
        r"\bterror(?:ism|ist)", r"\bcoup\b", r"armed conflicts?",
    ],
    "us_politics": [
        r"\bcongress", r"\bsenate\b", r"\bsenators?\b", r"\bhouse (?:republicans|democrats|speaker)\b",
        r"\brepublicans?\b", r"\bdemocrats?\b", r"(?-i:\bG\.?O\.?P\.?)", r"white house",
        r"supreme court", r"\belections?\b", r"\bmidterms?\b", r"\blegislation\b",
        r"government shutdown", r"\bshutdown\b", r"\bdebt (?:ceiling|limit)\b",
        r"executive orders?", r"\bimpeach", r"\blawmakers\b", r"\bfiscal\b",
        r"\bfederal budget\b", r"budget bill", r"\bbipartisan\b",
    ],
    "corporate": [
        r"\bearnings\b", r"quarterly (?:profit|results|revenue|sales|report)",
        r"\bprofits?\b", r"\brevenue\b", r"\bmergers?\b", r"\bacquisitions?\b",
        r"\bacquires?\b", r"\bbuyout\b", r"\btakeover\b", r"(?-i:\bIPO\b)",
        r"initial public offering", r"\blayoffs?\b", r"job cuts", r"chief executive",
        r"(?-i:\bC\.?E\.?O\.?)", r"\bbankruptcy\b", r"\bantitrust\b", r"\bshareholders?\b",
        r"\bbuybacks?\b", r"\bdividends?\b", r"\bapple\b", r"\bmicrosoft\b",
        r"\bamazon\b", r"\balphabet\b", r"\bgoogle\b", r"\bmeta\b", r"\btesla\b",
        r"\bbroadcom\b", r"\bberkshire\b", r"\bjpmorgan\b", r"\bboeing\b",
    ],
    "tech_innovation": [
        r"artificial intelligence", r"(?-i:\bA\.I\.)", r"(?-i:\bAI\b)", r"\bchatbots?\b",
        r"\bopenai\b", r"\bchatgpt\b", r"\banthropic\b", r"\bnvidia\b",
        r"\bchips?\b", r"\bchipmakers?\b", r"\bsemiconductors?\b", r"data cent(?:er|re)s?",
        r"quantum comput", r"\brobot", r"self-driving", r"autonomous vehicles?",
        r"cloud computing", r"\bbreakthrough\b", r"\binnovation\b", r"silicon valley",
        r"\bstart-?ups?\b", r"tech (?:giants?|companies|industry|sector)",
    ],
    "energy_commodities": [
        r"\boil\b", r"\bcrude\b", r"(?-i:\bOPEC)", r"\bgasoline\b", r"gas prices",
        r"natural gas", r"(?-i:\bLNG\b)", r"energy prices", r"\bbrent\b",
        r"\brefiner(?:y|ies)\b", r"\bcommodit(?:y|ies)\b", r"gold prices?",
        r"\bcopper\b", r"\bpipelines?\b",
    ],
    "climate_sustainability": [
        r"\bclimate\b", r"global warming", r"\bemissions\b", r"\bcarbon\b",
        r"\bgreenhouse\b", r"\brenewables?\b", r"\bsolar\b", r"wind (?:power|farms?|energy|turbines?)",
        r"clean energy", r"electric vehicles?", r"(?-i:\bEVs?\b)", r"(?-i:\bESG\b)",
        r"\bsustainab", r"paris (?:agreement|accord)", r"(?-i:\bCOP\d{2}\b)",
        r"\bhurricanes?\b", r"\bwildfires?\b", r"\bflood(?:s|ing)?\b", r"\bdrought\b",
        r"heat ?waves?", r"extreme weather", r"environmental protection agency",
        r"(?-i:\bE\.?P\.?A\.?\b)",
    ],
}

# Human-readable labels for charts and tables
CATEGORY_LABELS = {
    "monetary_policy": "Monetary policy (Fed, rates)",
    "macro_data": "Macroeconomic data",
    "trade_policy": "Trade policy & tariffs",
    "geopolitics": "Geopolitics & conflict",
    "us_politics": "US domestic politics",
    "corporate": "Corporate & business",
    "tech_innovation": "Technology & innovation",
    "energy_commodities": "Energy & commodities",
    "climate_sustainability": "Climate & sustainability",
}

# Classification scoring: headline and NYT tag hits count double, abstract hits
# count once; an article joins a category when its score reaches the threshold.
# One abstract mention alone is not enough; a headline or tag hit is.
HEADLINE_WEIGHT = 2
TAG_WEIGHT = 2
ABSTRACT_WEIGHT = 1
MIN_CATEGORY_SCORE = 2

# Front-page (print page A1) stories are the most salient: they get extra weight
# when daily news intensity is computed.
FRONT_PAGE_BONUS = 2      # front-page article weight = 1 + FRONT_PAGE_BONUS

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
HAC_MAXLAGS = 5             # Newey-West lags for regression standard errors
SHOCK_Z_THRESHOLD = 1.5     # a "news-shock day" for a category: intensity z-score >= 1.5
MIN_SHOCK_DAYS = 5          # skip the shock-day contrast if fewer days than this
N_BOOTSTRAP = 2000
RANDOM_SEED = 42
TOP_MOVE_DAYS = 15          # how many of the largest surprise days to list with headlines
