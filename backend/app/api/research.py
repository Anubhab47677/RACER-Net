import logging
from fastapi import APIRouter, HTTPException, Request

router = APIRouter(tags=["Research"])
logger = logging.getLogger(__name__)

@router.get("/research/reports")
def reports(request: Request):
    return {"reports": request.app.state.research_service.catalog()}

@router.get("/research/reports/{report_id}")
def report(report_id: str, request: Request):
    try:
        return request.app.state.research_service.read(report_id)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, "Report not available") from exc
    except (ValueError, OSError) as exc:
        logger.exception("Unable to read research report")
        raise HTTPException(500, "Report could not be read") from exc
