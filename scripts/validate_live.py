import asyncio, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
Path('data/validation').mkdir(parents=True, exist_ok=True)
os.environ.update(API_KEY='integration-only-key',REVIEWER_KEY='integration-only-reviewer',DATABASE_PATH='data/validation/integration.db',DEMO_MODE='0')
import httpx
from app.main import app

async def main():
 summary={'mode':'live_ollama','checks':[]}
 async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test',timeout=35) as client:
  headers={'X-API-Key':'integration-only-key'}
  upload=await client.post('/documents',headers=headers,files={'file':('solar.txt',b'Solar photovoltaic panels convert sunlight into electricity. Battery storage can shift electricity supply from daytime to nighttime.')})
  assert upload.status_code==200,upload.text
  summary['checks'].append({'name':'live_document_embedding','status':'passed',**upload.json()})
  async def research(question,high=False):
   start=time.monotonic()
   response=await client.post('/research',headers=headers,json={'question':question,'high_impact':high})
   assert response.status_code==200,response.text
   data=response.json()
   data['http_elapsed_ms']=round((time.monotonic()-start)*1000)
   return data
  os.environ['ENABLE_WEB']='0'
  missing=await research('What is the melting point of unobtainium?')
  assert missing['status']=='insufficient_evidence',missing
  summary['checks'].append({'name':'live_abstention','status':'passed','latency_ms':missing['http_elapsed_ms']})
  os.environ['ENABLE_WEB']='1'
  multi=await research('How do solar panels and battery storage supply electricity?')
  Path('data/validation/live-research-report.json').write_text(json.dumps(multi,indent=2))
  assert multi['status']=='completed',multi['trace']
  assert multi['claims'] and multi['http_elapsed_ms']<30000,multi
  for c in multi['claims']:
   assert c['quote'] in next(s['text'] for s in multi['sources'] if s['id']==c['evidence_id'])
  summary['checks'].append({'name':'live_multiple_source_research','status':'passed','latency_ms':multi['http_elapsed_ms'],
   'claims':len(multi['claims']),'sources':len(multi['sources']),'providers':list({s.get('provider','local_document') for s in multi['sources']}),
   'tokens':sum(t.get('tokens',0) for t in multi['trace'])})
  os.environ['ENABLE_WEB']='0'
  reports=await asyncio.gather(research('How do solar panels generate electricity?',True),research('How does battery storage supply electricity?'))
  assert reports[0]['status']=='pending_approval',reports[0]
  assert reports[1]['status']=='completed',reports[1]
  assert all(r['http_elapsed_ms']<30000 for r in reports)
  rid=reports[0]['id']
  unauthorized=await client.post('/reports/'+rid+'/approval',headers=headers,json={'actor':'tester','decision':'approved'})
  assert unauthorized.status_code==403
  approved=await client.post('/reports/'+rid+'/approval',headers={'X-Reviewer-Key':'integration-only-reviewer'},json={'actor':'live-integration-test','decision':'approved'})
  assert approved.json()['status']=='approved'
  repeated=await client.post('/reports/'+rid+'/approval',headers={'X-Reviewer-Key':'integration-only-reviewer'},json={'actor':'tester','decision':'rejected'})
  assert repeated.status_code==409
  summary['checks'].append({'name':'live_concurrent_requests','status':'passed','concurrency':2,'latency_ms':[r['http_elapsed_ms'] for r in reports]})
  summary['checks'].append({'name':'live_reviewer_authorization_and_approval','status':'passed'})
  summary['metrics']=(await client.get('/metrics',headers=headers)).json()
 Path('data/validation/live-validation.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary,indent=2),flush=True)
asyncio.run(main())
