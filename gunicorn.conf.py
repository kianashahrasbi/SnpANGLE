"""gunicorn config for the SnpANGLE web app.

    gunicorn -c gunicorn.conf.py wsgi:app

Memory is the main thing this config protects:

* Few processes, many threads. Each worker process reloads Flask + langextract
  + nltk (~150-250 MB resident). N processes multiply that; threads don't. The
  work here is I/O-bound (PubMed / iCite / Gemini HTTP), so threads give the
  concurrency without the per-process memory cost. Size `WEB_WORKERS` to the
  box: roughly (available_RAM_MB - 512) / 300.

  Default is 1: the Gemini "recently used model" hint in the Usage panel is
  the only cross-request state that isn't in the shared disk cache, and with
  one worker it can't disagree between processes. Bump `WEB_WORKERS` for
  throughput if the box has the RAM -- the panel just gets slightly less
  precise about which model is "recently used".

* `max_requests` recycles a worker after N requests so a slow leak in any
  dependency can't grow without bound — the worker is replaced with a fresh,
  small one.

* `timeout = 0` because a large "All" search is a single Server-Sent-Events
  response that streams for several minutes; the default 30 s would kill it
  mid-stream. Threads keep one slow stream from blocking the other workers.

Env vars: SNPANGLE_HOST / SNPANGLE_PORT (SNPANGLE_PORT supersedes the legacy
PORT), WEB_WORKERS, WEB_THREADS, LOG_LEVEL. Values in a project-root .env are
honored (loaded below).
"""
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
