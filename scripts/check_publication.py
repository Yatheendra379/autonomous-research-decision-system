"""Check staged files and Firebase assets without printing secret values."""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
secret_values = []
if (ROOT / '.env').exists():
    for line in (ROOT / '.env').read_text().splitlines():
        if '=' in line and not line.startswith('#'):
            key, value = line.split('=', 1)
            if any(word in key.upper() for word in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD')) and len(value) >= 12:
                secret_values.append(value.strip('"\''))
result = subprocess.run(['git', 'diff', '--cached', '--name-only', '-z'], cwd=ROOT, capture_output=True, check=True)
files = [ROOT / item.decode() for item in result.stdout.split(b'\0') if item]
files += [p for p in (ROOT / 'public').rglob('*') if p.is_file()]
errors = []
for path in files:
    relative = path.relative_to(ROOT)
    if path.name == '.env' or (path.name.startswith('.env.') and path.name != '.env.example') or any(part in relative.parts for part in ('data', '.venv', '.git', '.firebase')):
        errors.append(str(relative) + ': excluded runtime file')
        continue
    if not path.is_file():
        continue
    text = path.read_text(errors='replace')
    if any(value in text for value in secret_values):
        errors.append(str(relative) + ': contains a configured secret')
    if re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}', text):
        errors.append(str(relative) + ': credential pattern')
public_files = sorted(str(p.relative_to(ROOT / 'public')) for p in (ROOT / 'public').rglob('*') if p.is_file())
if set(public_files) != {'index.html', 'style.css', 'app.js', 'report.json', 'validation.json'}:
    errors.append('Unexpected Firebase publication file set')
if errors:
    raise SystemExit('\n'.join(errors))
print(json.dumps({'result': 'passed', 'staged_files_checked': len(files) - len(public_files), 'firebase_files': public_files}))
