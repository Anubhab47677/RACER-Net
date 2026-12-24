import test from 'node:test';
import assert from 'node:assert/strict';
import {health,predict,report} from '../src/services/api.js';
test('default requests use same-origin proxy',async t=>{
 t.mock.method(globalThis,'fetch',async(url)=>Response.json({url}));
 assert.equal((await health()).url,'/api/health');
 assert.equal((await report('risk_coverage')).url,'/api/research/reports/risk_coverage');
});
test('connection failures are actionable',async t=>{
 t.mock.method(globalThis,'fetch',async()=>{throw new TypeError('fetch failed')});
 await assert.rejects(health(),/backend server on port 8000/);
});
test('caller cancellation is forwarded',async t=>{
 t.mock.method(globalThis,'fetch',async(url,{signal})=>new Promise((resolve,reject)=>{
  if(signal.aborted) reject(signal.reason);
  else signal.addEventListener('abort',()=>reject(signal.reason),{once:true});
 }));
 const c=new AbortController();const pending=health(c.signal);c.abort();
 await assert.rejects(pending,{name:'AbortError'});
});
test('prediction remains multipart and preserves server error',async t=>{
 t.mock.method(globalThis,'fetch',async(url,init)=>{
  assert.equal(url,'/api/predict');assert.equal(init.body.get('seed'),'42');
  assert.equal(init.headers,undefined);
  return Response.json({detail:'Model artifacts or runtime unavailable; check server logs'},{status:503});
 });
 await assert.rejects(predict({file:new File(['png'],'test.png',{type:'image/png'}),text:'caption',model:'racer_full',seed:42}),/Model artifacts/);
});
