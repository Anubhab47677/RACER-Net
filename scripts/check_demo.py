"""Check the already-running single-server demonstration; --real exercises all four checkpoints."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import httpx
from PIL import Image
from scripts.check_integration import check, require, MODELS
from scripts.final_validation import verify_calibration

ROOT = Path(__file__).resolve().parents[1]
URL = 'http://127.0.0.1:8000'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real', action='store_true')
    args = parser.parse_args()
    try:
        with httpx.Client(timeout=60, trust_env=False) as client:
            check(client, frontend=URL, backend=URL, require_reports=True, real=False)
            catalog = client.get(URL+'/api/research/reports').json()['reports']
            for report in catalog:
                response = client.get(URL+'/api/research/reports/'+report['id'])
                response.raise_for_status()
                require(response.json()['row_count'] > 0, f'Empty report: {report["id"]}')
            for path in ('/models/calibration/label_mapping.json', '/results/phase6/calibration_summary.csv', '/api/not-an-endpoint'):
                require(client.get(URL+path).status_code==404, f'Unexpected exposure: {path}')
            if args.real:
                saved = json.loads((ROOT/'models/calibration/calibration_parameters.json').read_text(encoding='utf-8-sig'))
                buf = BytesIO(); Image.new('RGB',(224,224),(112,144,160)).save(buf,format='PNG')
                for model,seeds in MODELS.items():
                    for seed in seeds:
                        r=client.post(URL+'/api/predict',files={'image':('synthetic.png',buf.getvalue(),'image/png')},data={'text':'A synthetic image for integration testing.','model':model,'seed':str(seed)},timeout=300)
                        require(r.status_code==200, f'{model}/{seed}: HTTP {r.status_code}: {r.text[:500]}')
                        verify_calibration(r.json(),model,seed,saved)
                        print(f'[PASS] {model}/{seed}: real inference and calibration')
            print('DEMO VALIDATION PASSED' + (' — real inference included' if args.real else ' — real inference not tested'))
    except (httpx.HTTPError, RuntimeError, OSError, KeyError, ValueError, TypeError) as exc:
        raise SystemExit(f'DEMO VALIDATION FAILED: {exc}') from exc

if __name__ == '__main__':
    main()
