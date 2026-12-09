import asyncio
import hmac
import logging
import json
import os
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .core import Engine, Request, Store, extract

app = FastAPI(title='Research & Decision System', version='1.0.0')
store = Store(os.getenv('DATABASE_PATH', 'data/research.db'))
engine = Engine(store)
metrics = {'requests': 0, 'failures': 0, 'total_latency_ms': 0, 'tokens': 0, 'tool_or_model_failures': 0, 'timeouts': 0}


def authorize(x_api_key: str = Header(default='')):
    key = os.getenv('API_KEY', '')
    if not key or not hmac.compare_digest(key, x_api_key):
        raise HTTPException(401, 'Set API_KEY and supply X-API-Key')


def reviewer(x_reviewer_key: str = Header(default='')):
    key = os.getenv('REVIEWER_KEY', '')
    if not key or not hmac.compare_digest(key, x_reviewer_key):
        raise HTTPException(403, 'Reviewer credentials required')


@app.get('/', response_class=HTMLResponse)
async def index():
    return Path(__file__).with_name('index.html').read_text()


@app.get('/health')
async def health():
    return {'status': 'ok', 'mode': 'offline_demo' if engine.models.demo else 'ollama',
            'models': engine.models.names}


@app.post('/documents', dependencies=[Depends(authorize)])
async def documents(file: UploadFile = File(...)):
    data = await file.read(20 * 1024 * 1024 + 1)
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(413, 'Maximum document size is 20 MB')
    name = Path(file.filename or 'document.txt').name
    try:
        text = await asyncio.to_thread(extract, name, data)
        if not text.strip():
            raise ValueError('Document has no extractable text; scanned PDFs require OCR')
        count = await engine.ingest(name, 'document:' + name, text)
        return {'title': name, 'chunks': count}
    except ValueError as error:
        raise HTTPException(422, str(error))
    except Exception:
        raise HTTPException(503, 'Document parsing or embedding failed; check local models')


@app.post('/research', dependencies=[Depends(authorize)])
async def research(request: Request):
    metrics['requests'] += 1
    result = await engine.research(request)
    metrics['total_latency_ms'] += result['latency_ms']
    metrics['failures'] += result['status'] in ('failed', 'timed_out')
    metrics['tokens'] += sum(step.get('tokens', 0) for step in result['trace'])
    metrics['tool_or_model_failures'] += sum(not step.get('success', True) for step in result['trace'])
    metrics['timeouts'] += result['status'] == 'timed_out'
    logging.getLogger('research').info(json.dumps({'report_id': result['id'], 'status': result['status'], 'latency_ms': result['latency_ms']}))
    return result


@app.get('/reports/{rid}', dependencies=[Depends(authorize)])
async def report(rid: str):
    result = await asyncio.to_thread(store.get, rid)
    if not result:
        raise HTTPException(404, 'Report not found')
    return result


class Approval(BaseModel):
    actor: str = Field(min_length=1, max_length=100)
    decision: str = Field(pattern='^(approved|rejected)$')


@app.post('/reports/{rid}/approval', dependencies=[Depends(reviewer)])
async def approval(rid: str, body: Approval):
    try:
        return await asyncio.to_thread(store.approve, rid, body.actor, body.decision)
    except KeyError:
        raise HTTPException(404, 'Report not found')
    except ValueError as error:
        raise HTTPException(409, str(error))


@app.get('/metrics', dependencies=[Depends(authorize)])
async def get_metrics():
    return metrics
