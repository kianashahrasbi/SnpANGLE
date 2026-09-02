import os

from dotenv import load_dotenv

load_dotenv()

_host = os.environ.get("SNPANGLE_HOST", "0.0.0.0")
_port = os.environ.get("SNPANGLE_PORT") or os.environ.get("PORT", "5001")
bind = f"{_host}:{_port}"

worker_class = "gthread"
workers = int(os.environ.get("WEB_WORKERS", "1"))
threads = int(os.environ.get("WEB_THREADS", "8"))

timeout = 0
graceful_timeout = 30
keepalive = 5

max_requests = 300
max_requests_jitter = 50

accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info")
