"""Single-origin, loopback demonstration deployment of the compiled React app."""
from pathlib import Path
from fastapi import HTTPException
from starlette.staticfiles import StaticFiles
from .main import create_app
from .core.config import PROJECT_ROOT


def create_deployment_app(dist_dir=None, prediction_service=None, research_service=None):
    dist = Path(dist_dir or PROJECT_ROOT / 'frontend/dist').resolve()
    if not (dist / 'index.html').is_file():
        raise RuntimeError('Frontend build missing: run npm run build in frontend first.')
    app = create_app(prediction_service, research_service)
    # Keep the existing API, docs, validation and middleware; replace only dev root.
    app.router.routes[:] = [r for r in app.router.routes if not (
        getattr(r, 'path', None) == '/' and getattr(r, 'name', None) == 'root')]

    @app.api_route('/api/{unknown:path}', methods=['GET','HEAD','POST','PUT','PATCH','DELETE','OPTIONS'], include_in_schema=False)
    def unknown_api(unknown: str):
        raise HTTPException(status_code=404, detail='Unknown API endpoint')

    # The SPA uses hash navigation. No fallback to source or project-root files.
    app.mount('/', StaticFiles(directory=str(dist), html=True, follow_symlink=False), name='frontend')
    return app
