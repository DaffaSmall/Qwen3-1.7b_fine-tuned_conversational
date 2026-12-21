"""Seeded generators for the topics and tasks the teacher model writes about."""

import random

from .config import SEED, STYLES

_PORTS = [
    3000,
    3001,
    4000,
    4200,
    5000,
    5173,
    5432,
    6379,
    7860,
    8000,
    8001,
    8080,
    8443,
    8888,
    9000,
    9200,
    11434,
]

_EXTS = [
    ".log",
    ".tmp",
    ".bak",
    ".csv",
    ".json",
    ".py",
    ".txt",
    ".md",
    ".zip",
    ".env",
    ".cfg",
    ".ini",
    ".err",
    ".xml",
    ".yaml",
    ".sql",
]

_FOLDERS = [
    "logs",
    "dist",
    "build",
    "data",
    "backups",
    "exports",
    "temp",
    "cache",
    "src",
    "configs",
    "reports",
    "downloads",
    "scripts",
    "models",
    "assets",
]

_FILES = [
    "app.log",
    "error.log",
    "config.json",
    "notes.txt",
    "data.csv",
    "report.md",
    "server.py",
    "index.html",
    "readme.txt",
    "settings.ini",
    "dump.sql",
    "users.json",
    "output.txt",
    "train.log",
    "backup.zip",
]

_KEYWORDS = [
    "ERROR",
    "WARN",
    "TODO",
    "FIXME",
    "timeout",
    "exception",
    "failed",
    "localhost",
    "API_KEY",
    "port",
    "deprecated",
    "retry",
    "cuda",
    "OOM",
    "404",
]

_DOMAINS = [
    "github.com",
    "google.com",
    "cloudflare.com",
    "example.org",
    "pypi.org",
    "huggingface.co",
    "openai.com",
    "wikipedia.org",
    "reddit.com",
    "stackoverflow.com",
    "npmjs.com",
    "docker.com",
    "microsoft.com",
    "python.org",
]

_BINS = [
    "python",
    "git",
    "node",
    "npm",
    "pip",
    "docker",
    "ffmpeg",
    "curl",
    "code",
    "java",
    "nvcc",
    "cmake",
    "tar",
    "conda",
]

_PKGS = [
    "torch",
    "transformers",
    "datasets",
    "numpy",
    "pandas",
    "fastapi",
    "uvicorn",
    "requests",
    "pytest",
    "ruff",
    "scipy",
    "pillow",
]

_ENVS = [
    "PATH",
    "TEMP",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "PYTHONPATH",
    "CUDA_PATH",
    "HOMEPATH",
    "COMSPEC",
    "VIRTUAL_ENV",
]

_POSIX_ENVS = [
    "PATH",
    "HOME",
    "USER",
    "SHELL",
    "PYTHONPATH",
    "CUDA_VISIBLE_DEVICES",
    "VIRTUAL_ENV",
    "TMPDIR",
    "LANG",
    "HF_HOME",
]

_SVCS = [
    "Spooler",
    "wuauserv",
    "WinDefend",
    "Dnscache",
    "EventLog",
    "W32Time",
    "Dhcp",
    "Themes",
    "AudioSrv",
    "BITS",
    "LanmanServer",
]

_UNITS = [
    "nginx",
    "docker",
    "postgresql",
    "redis",
    "ssh",
    "cron",
    "systemd-journald",
    "caddy",
    "ollama",
    "containerd",
]

_DRIVES = ["C:", "D:", "E:"]

_MOUNTS = ["/", "/home", "/var", "/tmp", "/opt"]

_GIT_OPS = [
    "git status",
    "git log -n 5 --oneline",
    "git diff --stat",
    "git branch -a",
    "git stash list",
    "git show --stat HEAD",
    "git remote -v",
]

_WS_POOLS = [
    (
        "weather",
        [
            "Jakarta",
            "Tokyo",
            "London",
            "New York",
            "Seoul",
            "Bangkok",
            "Singapore",
            "Manila",
            "Taipei",
            "Osaka",
            "Sydney",
            "Melbourne",
            "Mumbai",
            "Dubai",
            "Cairo",
            "Paris",
            "Berlin",
            "Madrid",
            "Rome",
            "Amsterdam",
            "Zurich",
            "Toronto",
            "Vancouver",
            "Chicago",
            "Seattle",
            "Austin",
            "Boston",
            "Denver",
            "Miami",
            "Hanoi",
            "Kuala Lumpur",
            "Bali",
            "Surabaya",
            "Bandung",
        ],
    ),
    (
        "stock",
        [
            "NVDA Nvidia",
            "AAPL Apple",
            "MSFT Microsoft",
            "GOOGL Alphabet",
            "AMZN Amazon",
            "META Meta",
            "TSLA Tesla",
            "AMD AMD",
            "TSM TSMC",
            "ASML ASML",
            "AVGO Broadcom",
            "NFLX Netflix",
            "JPM JPMorgan",
            "V Visa",
            "INTC Intel",
            "QCOM Qualcomm",
            "ARM Arm",
            "PLTR Palantir",
        ],
    ),
    (
        "crypto",
        [
            "Bitcoin BTC",
            "Ethereum ETH",
            "Solana SOL",
            "XRP Ripple",
            "ADA Cardano",
            "DOGE Dogecoin",
            "AVAX Avalanche",
            "DOT Polkadot",
            "LINK Chainlink",
            "SUI Sui",
            "NEAR Near",
        ],
    ),
    (
        "fx",
        [
            "USD to IDR",
            "USD to JPY",
            "EUR to USD",
            "GBP to USD",
            "USD to SGD",
            "USD to KRW",
            "USD to THB",
            "USD to AUD",
            "USD to CAD",
            "USD to INR",
            "EUR to IDR",
            "USD to CNY",
        ],
    ),
    (
        "tech",
        [
            "Python latest release",
            "Ubuntu LTS latest release",
            "Rust latest release",
            "Node.js LTS version",
            "Go programming latest version",
            "Docker Engine latest release",
            "PostgreSQL latest version",
            "Redis latest release",
            "PyTorch latest release",
            "CUDA latest toolkit",
            "Debian stable version",
            "macOS latest release",
            "llama.cpp latest release",
        ],
    ),
    (
        "news",
        [
            "next SpaceX launch date",
            "F1 latest race winner",
            "Champions League score yesterday",
            "Premier League score yesterday",
            "NBA game result yesterday",
            "Gold price per ounce",
            "US 10 year treasury yield",
            "Brent crude oil price",
            "US inflation rate latest",
            "Bank Indonesia interest rate",
            "Federal Reserve interest rate current",
            "recent major earthquakes today",
            "top box office movie this weekend",
        ],
    ),
]

_FETCH_TOPICS = [
    "Python {v} release notes breaking changes",
    "Rust {v} stabilization changelog",
    "PostgreSQL {v} performance benchmarks",
    "Next.js {v} migration guide summary",
    "CVE-{y}-{n} vulnerability impact and patch",
    "Linux kernel {v} notable new features",
    "AMD Ryzen {m} TDP specs and review",
    "Intel Core Ultra {m} benchmark review",
    "NVIDIA RTX {g} VRAM and power draw",
    "{city} airport rail link ticket price and schedule",
    "{city} visa-free entry rules for tourists",
    "{city} public transit day pass cost",
    "{food} internal temperature and resting time guide",
    "{food} overnight marinade ratio and cook time",
    "{movie} Rotten Tomatoes consensus and runtime",
    "{game} patch {v} balance changes summary",
    "OpenAI API pricing per million tokens table",
    "Anthropic Claude API rate limits tier table",
    "Cloudflare R2 storage egress pricing details",
    "AWS S3 Glacier restore time and cost breakdown",
    "NASA {mission} launch window and payload details",
    "Eurostar {city} luggage allowance rules",
    "JR Pass {n}-day regional price comparison",
    "{lang} async runtime benchmark throughput article",
    "EU AI Act compliance deadline summary for startups",
    "GitHub Actions runner minutes free tier limits",
    "Stripe international card processing fee breakdown",
    "Samsung Galaxy S{s} camera sensor specs review",
    "iPhone {s} Pro battery life lab test results",
    "Sony WH-1000XM{x} multipoint bluetooth review",
]

_CMD_ERRS = [
    "Access is denied.",
    "The system cannot find the file specified.",
    "is not recognized as an internal or external command.",
    "The requested operation requires elevation.",
    "The process cannot access the file because it is being used by another process.",
    "The syntax of the command is incorrect.",
]

_BASH_ERRS = [
    "Permission denied",
    "No such file or directory",
    "command not found",
    "Operation not permitted",
    "Address already in use",
    "invalid option",
]

_NET_ERRS = [
    "HTTP 429 Too Many Requests",
    "HTTP 503 Service Unavailable",
    "Connection timed out after 15s",
    "DNS resolution failed",
    "SSL certificate verify failed",
    "No results returned for query",
]


def _style(i: int) -> str:
    # i % len(STYLES) lines up with the i % len(tasks) cycles, pinning each task to one style
    return random.Random(SEED + 90000 + i * 13).choice(STYLES)


def _gen_cmd_task(i: int) -> str:
    r = random.Random(SEED + i * 31)
    p, pid, ext = r.choice(_PORTS), r.randint(1200, 39999), r.choice(_EXTS)
    fd, fd2 = r.sample(_FOLDERS, 2)
    f1, f2 = r.sample(_FILES, 2)
    kw, dom, bn, pkg = r.choice(_KEYWORDS), r.choice(_DOMAINS), r.choice(_BINS), r.choice(_PKGS)
    ev, svc, drv, gop = r.choice(_ENVS), r.choice(_SVCS), r.choice(_DRIVES), r.choice(_GIT_OPS)
    tasks = [
        f"find what PID is listening on port {p} using netstat -ano and findstr",
        f"force-kill process PID {pid} with taskkill /PID {pid} /F",
        f"list all {ext} files recursively inside {fd} using dir /s /b",
        f"list files in {fd} sorted largest first with dir /o-s",
        f'search recursively for text "{kw}" inside *{ext} files using findstr /s /i',
        f'count lines in "{f1}" using find /c /v',
        f'create folder "{fd}" and copy "{f1}" into it using mkdir and copy',
        f'move "{f1}" into "{fd}" using move',
        f'delete "{f1}" quietly with del /f /q',
        f'print contents of "{f1}" using type',
        f'rename "{f1}" to "old_{f1}" using ren',
        f'show where "{bn}" is installed using where',
        f"print environment variable {ev} using echo %{ev}%",
        f'check Windows service "{svc}" status with sc query',
        f"run nslookup for {dom}",
        f"ping {dom} {r.randint(2, 6)} times using ping -n",
        f"check HTTP response headers for https://{dom} using curl -I",
        f"check free disk space on drive {drv} using wmic logicaldisk",
        f'compute SHA256 hash of "{f1}" using certutil -hashfile',
        f'compare "{f1}" and "{f2}" using fc',
        f'compress folder "{fd}" to "{fd}.tar.gz" using tar -czf',
        f'show directory tree with files inside "{fd}" using tree /f',
        f'check installed version of Python package "{pkg}" using pip show',
        f'run "{gop}" in the current repo',
    ]
    if i % 97 == 0:
        return f'check Windows processes matching "{bn}.exe" using tasklist /FI'
    if i % 83 == 0:
        return "flush DNS cache using ipconfig /flushdns"
    if i % 71 == 0:
        return f'list hidden files inside "{fd2}" using dir /a'
    if i % 67 == 0:
        return "check OS build line using systeminfo and findstr"
    if i % 59 == 0:
        return "query GPU name and VRAM usage using nvidia-smi"
    return tasks[i % len(tasks)]


def _gen_bash_task(i: int) -> str:
    r = random.Random(SEED + 50000 + i * 37)
    p, pid, ext = r.choice(_PORTS), r.randint(1200, 39999), r.choice(_EXTS)
    fd, _ = r.sample(_FOLDERS, 2)
    f1, f2 = r.sample(_FILES, 2)
    kw, dom, bn, pkg = r.choice(_KEYWORDS), r.choice(_DOMAINS), r.choice(_BINS), r.choice(_PKGS)
    ev, unit, mnt, gop = (
        r.choice(_POSIX_ENVS),
        r.choice(_UNITS),
        r.choice(_MOUNTS),
        r.choice(_GIT_OPS),
    )
    tasks = [
        f"check what process is listening on port {p} using ss -tulpn or lsof -i :{p}",
        f"terminate PID {pid} using kill -9 {pid}",
        f"find all *{ext} files inside {fd} using find",
        f"list files in {fd} sorted by size descending using ls -lhS",
        f'search recursively for "{kw}" in *{ext} files using grep -rn',
        f'count lines in "{f1}" using wc -l',
        f'create directory "{fd}" and copy "{f1}" into it using mkdir -p && cp',
        f'move "{f1}" into "{fd}" using mv',
        f'remove "{f1}" safely with rm -f',
        f'show last {r.randint(20, 100)} lines of "{f1}" using tail -n',
        f'make "{f1}" executable using chmod +x',
        f'locate binary "{bn}" using which {bn}',
        f"print environment variable ${ev} using echo",
        f'check status of service "{unit}" using systemctl status',
        f"check DNS records for {dom} using dig +short",
        f"ping {dom} {r.randint(2, 6)} times using ping -c",
        f"inspect HTTP response headers for https://{dom} using curl -I",
        f"check disk space on {mnt} using df -h {mnt}",
        f'compute SHA256 checksum of "{f1}" using sha256sum',
        f'diff "{f1}" and "{f2}" using diff -u',
        f'archive folder "{fd}" to "{fd}.tar.gz" using tar -czf',
        f'check folder sizes inside "{fd}" using du -sh',
        f'check installed version of Python package "{pkg}" using pip show',
        f'run "{gop}" in the current repo',
    ]
    return tasks[i % len(tasks)]


def _gen_ws_subj(i: int) -> str:
    cat, items = _WS_POOLS[i % len(_WS_POOLS)]
    it = items[(i // len(_WS_POOLS)) % len(items)]
    if cat == "weather":
        return f"current weather and forecast in {it}"
    if cat == "stock":
        return f"{it} stock price today"
    if cat == "crypto":
        return f"{it} price and 24h change"
    if cat == "fx":
        return f"{it} exchange rate right now"
    return it


def _gen_fetch_subj(i: int) -> str:
    r = random.Random(SEED + 19000 + i * 29)
    return _FETCH_TOPICS[i % len(_FETCH_TOPICS)].format(
        v=f"{r.randint(1, 16)}.{r.randint(0, 9)}",
        y=r.choice([2024, 2025, 2026]),
        n=r.randint(1000, 99999),
        m=r.choice(["7 9700X", "9 9950X", "5 9600X", "7 265K", "9 285K"]),
        g=r.choice(["4070 Ti", "4080 Super", "4090", "5070", "5080", "5090"]),
        city=r.choice(
            [
                "Tokyo",
                "Osaka",
                "Seoul",
                "Taipei",
                "Singapore",
                "Bangkok",
                "Zurich",
                "Milan",
                "Lisbon",
                "Vienna",
                "Prague",
                "London",
                "Paris",
                "Munich",
                "Sydney",
            ]
        ),
        food=r.choice(
            [
                "pork shoulder",
                "chicken thighs",
                "beef brisket",
                "sourdough boule",
                "salmon fillet",
                "duck breast",
                "rack of lamb",
                "focaccia",
                "ramen chashu",
            ]
        ),
        movie=r.choice(
            [
                "Dune Part Two",
                "Oppenheimer",
                "Past Lives",
                "Poor Things",
                "The Holdovers",
                "Arrival",
                "Blade Runner 2049",
                "Parasite",
                "Interstellar",
            ]
        ),
        game=r.choice(
            [
                "Elden Ring",
                "Helldivers 2",
                "Baldur's Gate 3",
                "Cyberpunk 2077",
                "Valorant",
                "Counter-Strike 2",
                "Monster Hunter Wilds",
                "Path of Exile 2",
            ]
        ),
        mission=r.choice(
            [
                "Europa Clipper",
                "Artemis II",
                "Artemis III",
                "Dragonfly",
                "Nancy Grace Roman",
                "VIPER",
            ]
        ),
        lang=r.choice(["Rust Tokio", "Go net/http", "Python asyncio", "Node.js", "Bun", "Zig"]),
        s=r.choice(["15", "16", "17", "24", "25", "26"]),
        x=r.choice(["4", "5", "6"]),
    )


def _gen_py_task(i: int) -> str:
    r = random.Random(SEED + 33000 + i * 41)
    a, b = r.randint(1200, 999999), r.randint(13, 987)
    amt, pct, yrs = (
        r.randint(150, 25000),
        r.choice([4.5, 5.2, 6.8, 7.5, 8.0, 12.5, 15.0, 22.0]),
        r.randint(2, 30),
    )
    tasks = [
        f"divide {a} by {b} rounded to 4 decimal places",
        f"multiply {r.randint(1111, 9999)} by {r.randint(111, 999)}",
        f"compound interest investing ${r.randint(100, 1500)} monthly at {pct}% APR for {yrs} years",
        f"monthly payment on a ${amt * 10} loan at {pct}% APR over {yrs} years",
        f"split a ${r.randint(60, 420)} dinner bill across {r.randint(3, 9)} people with {r.choice([8, 9, 10])}% tax and {r.choice([15, 18, 20])}% tip",
        f"final price of a ${amt} item after {r.choice([12, 15, 20, 25, 35])}% discount and {r.choice([6, 7, 8, 10])}% sales tax",
        f"gross profit margin when cost is ${r.randint(18, 400)} and sale price is ${r.randint(420, 950)}",
        f"days between 2025-{r.randint(1, 12):02d}-{r.randint(1, 28):02d} and 2026-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}",
        f"hours and minutes between {r.randint(0, 11):02d}:{r.randint(10, 55):02d} and {r.randint(12, 23):02d}:{r.randint(10, 55):02d}",
        f"SHA-256 hash of string '{r.choice(['hello', 'launch', 'token', 'alpha', 'delta'])}_{r.randint(100, 9999)}'",
        f"Base64 encode '{r.choice(['user', 'key', 'cfg', 'app'])}:{r.randint(1000, 99999)}'",
        f"mean, median, and sample stdev of {[r.randint(10, 250) for _ in range(6)]}",
        f"convert {r.randint(-15, 42)} Celsius to Fahrenheit and {r.randint(15, 300)} km to miles",
        f"check if {r.randint(1009, 99991)} is prime and list its prime factors",
        f"compute the {r.randint(15, 40)}th Fibonacci number",
        f"compute {r.randint(10, 20)} choose {r.randint(3, 7)} combinations",
        f"unit price comparison: {r.randint(6, 16)}oz for ${r.randint(3, 9)}.99 vs {r.randint(20, 48)}oz for ${r.randint(10, 24)}.49",
        f"convert {r.randint(0, 23):02d}:{r.randint(0, 59):02d} UTC to Asia/Jakarta WIB time",
        f"GCD and LCM of {r.randint(24, 960)} and {r.randint(36, 980)}",
        f"generate a random {r.randint(12, 20)}-character alphanumeric password (seed {i})",
    ]
    return tasks[i % len(tasks)]


def _gen_direct_subj(i: int) -> str:
    r = random.Random(SEED + 77000 + i * 19)
    topics = [
        f"capital of {r.choice(['Portugal', 'Poland', 'Morocco', 'Vietnam', 'Norway', 'Peru', 'Croatia', 'Thailand', 'Austria', 'Chile'])}",
        f"choosing between {r.choice(['tacos', 'ramen', 'bibimbap', 'pho', 'smash burgers'])} and {r.choice(['pizza', 'sushi', 'pad thai', 'shawarma', 'burrito'])} tonight",
        f"venting about {r.choice(['a brutal commute', 'a 3 hour meeting that could be an email', 'spilling coffee on keyboard', 'insomnia at 3am', 'neighbors drilling at 7am'])}",
        f"pet antics: {r.choice(['cat knocked over water glass', 'dog stole a whole sandwich', 'cat sat directly on laptop during call', 'dog scared of a cardboard box'])}",
        f"quick plain-English explanation of how {r.choice(['a microwave', 'noise cancelling headphones', 'induction stove', 'QR codes', 'GPS', 'touchscreens', 'a fridge compressor'])} works",
        f"quick {r.choice(['sci-fi movie', 'thriller series', 'short novel', 'indie game', 'podcast'])} recommendation",
        f"quick dinner idea with {r.choice(['eggs, rice, and garlic', 'chicken thighs, soy sauce, and noodles', 'canned tuna, mayo, and bread', 'pasta, butter, and parmesan'])}",
        f"lighthearted debate: {r.choice(['is cereal soup', 'is a hotdog a sandwich', 'pineapple on pizza', 'dark mode vs light mode', 'iced coffee in heavy rain'])}",
    ]
    return topics[i % len(topics)]
