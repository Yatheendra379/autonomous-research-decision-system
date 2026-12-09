#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
if [ ! -f .env ]; then
  .venv/bin/python - <<'PY'
import secrets, os
from pathlib import Path
content = Path('.env.example').read_text().replace('replace-with-a-long-random-key', secrets.token_urlsafe(32)).replace('use-a-separate-long-random-key', secrets.token_urlsafe(32))
fd = os.open('.env', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, 'w') as f:
    f.write(content)
PY
fi
set -a
. ./.env
set +a
exec .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port "${PORT:-8000}"
