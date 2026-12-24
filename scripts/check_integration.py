"""Live HTTP smoke checks against the running local development application."""
import argparse
from io import BytesIO
import math
import httpx
from PIL import Image

MODELS={'racer_full':[42,123,2026],'equal':[42]}

def require(condition,message):
    if not condition: raise RuntimeError(message)

def validate_prediction(data,model,seed):
    require(data['model']==model and data['seed']==seed,'Wrong model/seed')
    require(data['calibrated'] is True,'Calibration not enabled')
    for key in ('probabilities','raw_probabilities','fusion_weights'):
        values=list(data[key].values())
        require(len(values)==2 and all(math.isfinite(v) and 0<=v<=1 for v in values) and math.isclose(sum(values),1,abs_tol=1e-5),f'Invalid {key}')
    require(math.isclose(data['confidence'],max(data['probabilities'].values()),abs_tol=1e-6),'Confidence mismatch')
    require(data['accepted']==(data['confidence']>=data['calibration']['confidence_threshold']),'Acceptance mismatch')
    require(data['prediction']==(data['model_prediction'] if data['accepted'] else 'uncertain'),'Prediction mismatch')
    a=data['modality_attribution']
    require(a['method']=='standardized_mean_occlusion' and a['probability_space']=='uncalibrated','Unexpected attribution method')
    for m in ('image','text'):
        require(math.isclose(a[m+'_effect'],a['full_probability']-a['without_'+m+'_probability'],abs_tol=1e-6),'Attribution mismatch')
    require((data['modality_reliability'] is None)==(model=='equal'),'Reliability mismatch')

def check(client, frontend='http://127.0.0.1:5173', backend='http://127.0.0.1:8000', real=False, require_reports=False):
    direct=client.get(backend+'/api/health');direct.raise_for_status()
    page=client.get(frontend+'/');page.raise_for_status()
    require('text/html' in page.headers.get('content-type',''),'Frontend is not HTML')
    proxy=client.get(frontend+'/api/health');proxy.raise_for_status()
    require(proxy.json()['status']=='ok' and proxy.json()['supported_models']==MODELS and proxy.json()['service']==direct.json()['service'],'Wrong API or supported models')
    print('[PASS] Frontend, backend and same-origin proxy')
    url=frontend+'/api/research/reports'
    response=client.get(url);response.raise_for_status()
    reports=response.json()['reports'];require(len(reports)==10,'Expected 10 report types')
    missing=[]
    for item in reports:
        if not item['available']: missing.append(item['id']);continue
        r=client.get(url+'/'+item['id']);r.raise_for_status();d=r.json()
        require(d['report']==item['id'] and d['columns'] and d['row_count']==len(d['rows']),f'Invalid report: {item["id"]}')
        print(f'[PASS] {item["id"]}: {d["row_count"]} rows')
    if missing: print('[MISSING REPORTS]',', '.join(missing))
    require(not require_reports or not missing,'Export missing aggregate reports from Colab (Phase 7.10)')
    bad=client.get(url+'/private_predictions');require(bad.status_code==404,'Unexpected private report access')
    r=client.post(frontend+'/api/predict',files={'image':('broken.png',b'not an image','image/png')},data={'text':'caption','model':'racer_full','seed':'42'})
    require(r.status_code==422,f'Invalid image should return 422; got {r.status_code}')
    print('[PASS] Invalid input and private report rejection')
    if real:
        buf=BytesIO();Image.new('RGB',(224,224),(112,144,160)).save(buf,format='PNG')
        for model in ('racer_full','equal'):
            r=client.post(frontend+'/api/predict',files={'image':('synthetic.png',buf.getvalue(),'image/png')},data={'text':'A synthetic image for integration testing.','model':model,'seed':'42'},timeout=300)
            require(r.status_code==200,f'{model} prediction failed: HTTP {r.status_code}: {r.text[:500]}')
            validate_prediction(r.json(),model,42)
            print(f'[PASS] Real local {model}/42 inference through frontend proxy')
    else: print('[SKIPPED] Real inference; add --real')
    print('LIVE INTEGRATION CHECKS PASSED (not a browser UI or accuracy test)')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real',action='store_true')
    parser.add_argument('--require-reports',action='store_true')
    args=parser.parse_args()
    try:
        with httpx.Client(timeout=60,trust_env=False) as client: check(client,real=args.real,require_reports=args.require_reports)
    except (httpx.HTTPError,RuntimeError,KeyError,ValueError,TypeError) as exc:
        raise SystemExit(f'INTEGRATION FAILED: {exc}') from exc

if __name__=='__main__': main()
