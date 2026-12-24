"""Start only this project's loopback development servers. Ctrl+C stops both."""
import argparse
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import json
import webbrowser

ROOT = Path(__file__).resolve().parents[1]

def port_available(port):
    with socket.socket() as sock:
        try:
            sock.bind(('127.0.0.1',port))
            return True
        except OSError:
            return False

def wait_ready(process,url,log,timeout=60):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if process.poll() is not None:
            raise RuntimeError(f'Server exited ({process.returncode}). Read {log}')
        try:
            with urllib.request.urlopen(url,timeout=2) as response:
                data=json.load(response)
                if data.get('status')=='ok' and data.get('service')=='RACER-Net':
                    return
        except (OSError,ValueError):
            pass
        time.sleep(.4)
    raise RuntimeError(f'API not ready: {url}. Read {log}')

def stop(process):
    if process.poll() is not None: return
    process.terminate()
    try: process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill();process.wait()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args()
    node=shutil.which('node')
    vite=ROOT/'frontend/node_modules/vite/bin/vite.js'
    if not node or not vite.is_file():
        raise SystemExit('Node or Vite missing. Install Node.js, then run npm install in frontend.')
    for port in (8000,5173):
        if not port_available(port):
            raise SystemExit(f'Port {port} already in use. Stop your existing server first; no processes were killed.')
    logs=ROOT/'logs';logs.mkdir(exist_ok=True)
    children=[]
    try:
        for name,cmd,cwd,url in (
            ('backend',[sys.executable,'-m','uvicorn','backend.app.main:app','--host','127.0.0.1','--port','8000'],ROOT,'http://127.0.0.1:8000/api/health'),
            ('frontend',[node,str(vite),'--host','127.0.0.1','--port','5173','--strictPort'],ROOT/'frontend','http://127.0.0.1:5173/api/health'),
        ):
            log=logs/f'{name}.log'
            with log.open('w',encoding='utf-8') as output:
                child=subprocess.Popen(cmd,cwd=cwd,stdout=output,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            children.append(child)
            print(f'Starting {name}; log: {log}',flush=True)
            wait_ready(child,url,log)
            print(f'[PASS] {name} API reachable',flush=True)
        print('RACER-Net: http://127.0.0.1:5173\nSwagger: http://127.0.0.1:8000/docs\nCtrl+C stops both servers.',flush=True)
        if not args.no_browser: webbrowser.open('http://127.0.0.1:5173')
        while all(p.poll() is None for p in children): time.sleep(.5)
        raise RuntimeError('A server exited. Check logs/backend.log and logs/frontend.log.')
    except KeyboardInterrupt:
        print('\nStopping RACER-Net...',flush=True)
    finally:
        for child in reversed(children): stop(child)

if __name__=='__main__': main()
