"""Build and launch the local demonstration on one loopback server (port 8000)."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import webbrowser
from scripts.start_local import port_available, wait_ready, stop

ROOT = Path(__file__).resolve().parents[1]
URL = 'http://127.0.0.1:8000'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    if not port_available(8000):
        raise SystemExit('Port 8000 is already occupied. Stop your previous RACER-Net server first. No process was killed.')
    node = shutil.which('node')
    vite = ROOT / 'frontend/node_modules/vite/bin/vite.js'
    if not node or not vite.is_file():
        raise SystemExit('Install Node.js and run npm install in frontend first.')
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    # Explicit process environment overrides Vite .env files at build time.
    env['VITE_API_BASE_URL'] = ''
    env['PYTHONUTF8'] = '1'
    build_log = logs / 'demo_build.log'
    print('Building React frontend...', flush=True)
    with build_log.open('w', encoding='utf-8') as f:
        result = subprocess.run([node, str(vite), 'build'], cwd=ROOT/'frontend', env=env, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode or not (ROOT/'frontend/dist/index.html').is_file():
        raise SystemExit(f'Frontend build failed. Read {build_log}')
    print('[PASS] Frontend build', flush=True)
    log = logs / 'demo_server.log'
    child = None
    try:
        with log.open('w', encoding='utf-8') as f:
            child = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'backend.app.deployment:create_deployment_app', '--factory', '--host', '127.0.0.1', '--port', '8000', '--workers', '1'], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        wait_ready(child, URL+'/api/health', log)
        print(f'[PASS] Demo API reachable\nRACER-Net: {URL}\nSwagger: {URL}/docs\nCtrl+C stops the server.', flush=True)
        if not args.no_browser:
            webbrowser.open(URL)
        while child.poll() is None:
            time.sleep(.5)
        raise RuntimeError(f'Demo server exited. Read {log}')
    except KeyboardInterrupt:
        print('\nStopping RACER-Net demo...', flush=True)
    finally:
        if child is not None:
            stop(child)

if __name__ == '__main__':
    main()
