"""WSGI entrypoint for production servers.

    gunicorn -c gunicorn.conf.py wsgi:app

app.py already chdir's to its own directory on import, so relative paths
(templates/, cache/, .env) resolve the same way they do in local dev.
"""
from app import app

if __name__ == "__main__":
    import os
    host = os.environ.get("SNPANGLE_HOST", "0.0.0.0")
    port = int(os.environ.get("SNPANGLE_PORT") or os.environ.get("PORT", "5001"))
    app.run(host=host, port=port)
