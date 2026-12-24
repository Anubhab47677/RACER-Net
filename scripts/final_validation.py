"""Final local validation. No training, downloads, or server/process termination."""
import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

from scripts.check_integration import check, validate_prediction, MODELS, require

ROOT = Path(__file__).resolve().parents[1]


def verify_calibration(data, model, seed, saved):
    """Validate API contract and independently recompute temperature scaling."""
    validate_prediction(data, model, seed)
    key = f'{"B4D_Equal_Fusion" if model == "equal" else model}_{seed}'
    cfg = saved[key]
    for name in ('temperature', 'confidence_threshold', 'target_validation_coverage'):
        require(math.isclose(data['calibration'][name], cfg[name], abs_tol=1e-9), f'{key}: {name} does not match saved calibration')
    temperature = cfg['temperature']
    require(math.isfinite(temperature) and temperature > 0, 'Invalid temperature')
    raw = data['raw_probabilities']
    require(math.isclose(max(raw.values()), data['raw_confidence'], abs_tol=1e-6), 'Raw confidence mismatch')
    scores = {k: math.log(max(raw[k], 1e-12)) for k in ('authentic', 'misleading')}
    peak = max(scores.values())
    exps = {k: math.exp((v - peak) / temperature) for k,v in scores.items()}
    for k, v in exps.items():
        require(math.isclose(data['probabilities'][k], v/sum(exps.values()), abs_tol=1e-6), 'Temperature scaling mismatch')
    label = 'misleading' if data['raw_label'] == 0 else 'authentic'
    require(math.isclose(raw[label], max(raw.values()), abs_tol=1e-6), 'Raw class mismatch')
    require(data['model_prediction'] == ('potentially_misleading' if label == 'misleading' else 'likely_authentic'), 'Label mapping mismatch')
    attribution = data['modality_attribution']
    require(attribution['target_raw_label'] == data['raw_label'], 'Attribution target mismatch')
    require(math.isclose(attribution['full_probability'], raw[label], abs_tol=1e-6), 'Attribution probability mismatch')
    if model == 'equal':
        require(all(math.isclose(v,.5,abs_tol=1e-6) for v in data['fusion_weights'].values()), 'Equal fusion is not 50/50')
    else:
        rel = data['modality_reliability']
        require(all(math.isfinite(v) and 0<=v<=1 for v in rel.values()), 'Invalid reliability')
        require(math.isclose(data['fusion_weights']['image'], .5+.5*(rel['image']-rel['text']), abs_tol=1e-6), 'Adaptive weight formula mismatch')


def live_validation():
    import httpx
    from PIL import Image, ImageDraw
    saved = json.loads((ROOT/'models/calibration/calibration_parameters.json').read_text(encoding='utf-8-sig'))
    url = 'http://127.0.0.1:5173'
    with httpx.Client(timeout=60, trust_env=False) as client:
        check(client, require_reports=True, real=False)
        reports = client.get(url+'/api/research/reports').json()['reports']
        for r in reports:
            resp = client.get(url+'/api/research/reports/'+r['id']); resp.raise_for_status()
            require(resp.json()['row_count'] > 0, f'Empty report: {r["id"]}')
        buf = BytesIO(); im = Image.new('RGB',(224,224),'#edf4ff')
        ImageDraw.Draw(im).rectangle((45,45,179,179),fill='#225588'); im.save(buf,format='PNG')
        def predict(model,seed):
            r = client.post(url+'/api/predict', files={'image':('synthetic.png',buf.getvalue(),'image/png')}, data={'text':'A blue square on a pale background.','model':model,'seed':str(seed)}, timeout=300)
            require(r.status_code==200, f'{model}/{seed}: HTTP {r.status_code}: {r.text[:500]}')
            d=r.json(); verify_calibration(d,model,seed,saved); return d
        for model,seeds in MODELS.items():
            for seed in seeds:
                first=predict(model,seed); second=predict(model,seed)
                for field in ('probabilities','raw_probabilities','fusion_weights'):
                    require(all(math.isclose(v,second[field][k],abs_tol=1e-6) for k,v in first[field].items()),f'{model}/{seed}: repeatability failed for {field}')
                require(first['prediction']==second['prediction'], 'Repeated decision changed')
                print(f'[PASS] {model}/{seed}: calibration, attribution and repeatability')
        print('LIVE VALIDATION PASSED — 4 model/seed combinations, 10 nonempty reports')


def junit_counts(path):
    root=ET.parse(path).getroot()
    cases=list(root.iter('testcase'))
    counts={'tests':len(cases),'failures':0,'errors':0,'skipped':0}
    for case in cases:
        for name,tag in [('failures','failure'),('errors','error'),('skipped','skipped')]:
            counts[name]+=int(case.find(tag) is not None)
    return counts


def run_stage(name,command,cwd,env,output):
    print(f'\n=== {name} ===',flush=True)
    with (output/f'{name}.log').open('w',encoding='utf-8') as log:
        proc=subprocess.Popen(command,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        for line in proc.stdout:
            print(line,end='',flush=True);log.write(line)
        rc=proc.wait()
    return {'stage':name,'exit_code':rc,'status':'PASS' if rc==0 else 'FAIL'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live',action='store_true',help='Check already-running servers; does not start or stop them')
    args=parser.parse_args()
    if args.live:
        try: live_validation()
        except Exception as exc: raise SystemExit(f'LIVE VALIDATION FAILED: {exc}') from exc
        return
    out=ROOT/'logs'/('final_validation_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env['RACER_RUN_REAL_API']='1';env['PYTHONUTF8']='1'
    # Use installed local dependencies only; do not run npm install or upgrade packages.
    node=shutil.which('node')
    stages=[]
    junit=out/'backend.xml'
    try:
        backend=run_stage('backend',[sys.executable,'-m','pytest','backend/tests','-v',f'--junitxml={junit}'],ROOT,env,out)
        if junit.is_file():
            backend['counts']=junit_counts(junit)
            if not backend['counts']['tests'] or backend['counts']['skipped'] or backend['counts']['errors'] or backend['counts']['failures']: backend['status']='FAIL'
        else: backend['status']='FAIL'
        stages.append(backend)
        if node:
            files=sorted(str(p) for p in (ROOT/'frontend/tests').glob('*.test.js'))
            stages.append(run_stage('frontend_tests',[node,'--test',*files],ROOT/'frontend',env,out) if files else {'stage':'frontend_tests','status':'FAIL','reason':'No test files'})
            vite=ROOT/'frontend/node_modules/vite/bin/vite.js'
            stages.append(run_stage('frontend_build',[node,str(vite),'build'],ROOT/'frontend',env,out) if vite.is_file() else {'stage':'frontend_build','status':'FAIL','reason':'Run npm install in frontend'})
        else: stages.append({'stage':'frontend','status':'FAIL','reason':'Node.js missing'})
    finally:
        summary={'utc':datetime.now(timezone.utc).isoformat(),'stages':stages,'note':'Live HTTP validation and manual browser checks are separate. Passing tests does not establish accuracy or production security.'}
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(f'\nReport: {out / "summary.json"}')
    if len(stages)!=3 or any(x['status']!='PASS' for x in stages): raise SystemExit('FINAL AUTOMATED VALIDATION FAILED — inspect logs')
    print('FINAL AUTOMATED VALIDATION PASSED — now run --live and manual checks')

if __name__=='__main__': main()
