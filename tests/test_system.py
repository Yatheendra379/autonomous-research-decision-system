import asyncio
import json
import pytest
from app.core import Engine, Request, Store, rank, split

@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv('DEMO_MODE', '1')
    monkeypatch.setenv('ENABLE_WEB', '0')
    return Engine(Store(str(tmp_path / 'test.db')))

@pytest.mark.asyncio
async def test_grounded_report_and_memory(engine):
    await engine.ingest('notes', 'document:notes', 'Solar panels generate electricity from sunlight. Battery storage supplies electricity at night.')
    r = await engine.research(Request(question='How do solar panels generate electricity?', session_id='one'))
    assert r['status'] == 'completed'
    assert r['claims']
    assert r['latency_ms'] < 30000
    for c in r['claims']:
        assert c['text'] == c['quote']
        assert c['quote'] in next(s['text'] for s in r['sources'] if s['id'] == c['evidence_id'])
    assert engine.store.memory('one') == [r['question']]

@pytest.mark.asyncio
async def test_no_evidence_abstains(engine):
    r = await engine.research(Request(question='Should we use quantum batteries?'))
    assert r['status'] == 'insufficient_evidence'
    assert not r['claims']

@pytest.mark.asyncio
async def test_approval_is_explicit_and_final(engine):
    await engine.ingest('notes', 'document:notes', 'Solar panels generate electricity from sunlight.')
    r = await engine.research(Request(question='Invest in solar panels?', high_impact=True))
    assert r['status'] == 'pending_approval'
    assert engine.store.approve(r['id'], 'reviewer', 'approved')['status'] == 'approved'
    with pytest.raises(ValueError):
        engine.store.approve(r['id'], 'reviewer', 'rejected')

@pytest.mark.asyncio
async def test_concurrent_requests(engine):
    reports = await asyncio.gather(*(engine.research(Request(question='Research solar energy')) for _ in range(8)))
    assert len({r['id'] for r in reports}) == 8
    assert all(r['latency_ms'] < 30000 for r in reports)

@pytest.mark.asyncio
async def test_model_failure_is_closed(engine, monkeypatch):
    async def broken(*args):
        raise RuntimeError('unavailable')
    monkeypatch.setattr(engine.models, 'generate', broken)
    r = await engine.research(Request(question='Research solar energy'))
    assert r['status'] == 'failed'
    assert not r['claims']

@pytest.mark.asyncio
async def test_invented_claim_rejected(engine, monkeypatch):
    await engine.ingest('notes', 'document:notes', 'Solar panels generate electricity from sunlight.')
    async def fake(role, *args):
        if role == 'Analyst':
            return {'claims': [{'text': 'Solar panels work forever.', 'quote': 'Solar panels work forever.', 'evidence_id': 'invented'}]}
        return {}
    engine.models.demo = False
    monkeypatch.setattr(engine.models, 'generate', fake)
    async def embedding(texts):
        return [[1.0]*256 for _ in texts]
    monkeypatch.setattr(engine.models, 'embed', embedding)
    r = await engine.research(Request(question='How do solar panels generate electricity?'))
    assert not r['claims']
    assert r['status'] == 'insufficient_evidence'


def test_long_document_overlap():
    chunks = split(' '.join('token'+str(i) for i in range(2000)))
    assert len(chunks) > 4
    assert chunks[0].split()[-75:] == chunks[1].split()[:75]

@pytest.mark.asyncio
async def test_tool_failure_does_not_invent_evidence(engine, monkeypatch):
    async def broken(*args):
        raise OSError('offline')
    monkeypatch.setattr(engine, 'tool', broken)
    r = await engine.research(Request(question='Research solar energy'))
    assert r['status'] == 'insufficient_evidence'
    assert not r['claims']
    assert any(not x['success'] for x in r['trace'])

@pytest.mark.asyncio
async def test_api_authorization_and_reviewer_separation(tmp_path, monkeypatch):
    monkeypatch.setenv('DATABASE_PATH', str(tmp_path / 'api.db'))
    monkeypatch.setenv('API_KEY', 'research-key')
    monkeypatch.setenv('REVIEWER_KEY', 'review-key')
    from app.main import app
    import httpx
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        assert (await client.post('/research', json={'question':'Solar energy?'})).status_code == 401
        r = await client.post('/reports/unknown/approval', headers={'X-API-Key':'research-key'}, json={'actor':'a','decision':'approved'})
        assert r.status_code == 403
        r = await client.post('/reports/unknown/approval', headers={'X-Reviewer-Key':'review-key'}, json={'actor':'a','decision':'approved'})
        assert r.status_code == 404

@pytest.mark.asyncio
async def test_unknown_excerpt_selection_is_discarded(engine, monkeypatch):
    await engine.ingest('notes', 'document:notes', 'Solar panels generate electricity from sunlight.')
    engine.models.demo = False
    async def fake(role, *args):
        return {'selected_ids': ['invented:0']} if role == 'Analyst' else {}
    async def local(name, arguments):
        return rank(arguments['query'], engine.store.chunks(), None) if name == 'document_search' else []
    monkeypatch.setattr(engine.models, 'generate', fake)
    monkeypatch.setattr(engine, 'tool', local)
    report = await engine.research(Request(question='How do solar panels generate electricity?'))
    assert not report['claims']
    assert report['status'] == 'insufficient_evidence'

@pytest.mark.asyncio
async def test_model_retry_and_fallback(engine, monkeypatch):
    import httpx
    engine.models.demo = False
    engine.models.names = ['broken-model', 'working-model']
    calls = []
    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, url, json):
            calls.append(json['model'])
            if json['model'] == 'broken-model':
                raise httpx.ConnectError('offline')
            return httpx.Response(200, request=httpx.Request('POST', url), json={
                'message': {'content': '{"queries":[]}'}, 'eval_count': 10, 'prompt_eval_count': 20})
    monkeypatch.setattr(httpx, 'AsyncClient', Client)
    trace = []
    assert await engine.models.generate('Researcher', 'question', trace) == {'queries': []}
    assert calls == ['broken-model', 'broken-model', 'working-model']
    assert trace[-1]['tokens'] == 30


def test_external_relevance_filter():
    items = [{'text': 'Solar panels convert sunlight into electricity.', 'score':0, 'coverage':0},
             {'text': 'Bananas contain potassium.', 'score':0, 'coverage':0}]
    assert len(Engine.score_external('solar panels electricity', items)) == 1

@pytest.mark.asyncio
async def test_deadline_returns_no_claims(engine, monkeypatch):
    original = asyncio.wait_for
    async def slow(*args):
        await asyncio.sleep(1)
        return {}
    async def bounded(coro, timeout):
        return await original(coro, timeout=.01)
    monkeypatch.setattr(engine.models, 'generate', slow)
    monkeypatch.setattr(asyncio, 'wait_for', bounded)
    report = await engine.research(Request(question='What does the evidence show?'))
    assert report['status'] == 'timed_out'
    assert report['claims'] == []
    assert not report['recommendation']


def test_document_formats():
    from app.core import extract
    import io
    from docx import Document
    assert 'solar' in extract('data.json', b'{"topic":"solar"}')
    assert 'solar' in extract('data.html', b'<p>solar</p>')
    assert 'solar' in extract('data.csv', b'topic\nsolar')
    doc = Document()
    doc.add_paragraph('Solar energy')
    table = doc.add_table(rows=1, cols=1)
    table.cell(0,0).text = 'Battery storage'
    buffer = io.BytesIO()
    doc.save(buffer)
    result = extract('data.docx', buffer.getvalue())
    assert 'Solar energy' in result and 'Battery storage' in result
    with pytest.raises(ValueError):
        extract('program.exe', b'not a document')
