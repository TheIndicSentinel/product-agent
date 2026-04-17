"""
Main entry point for the Product Agent application.
Initializes FastAPI, mounts static files, configures templates, and includes API routes.
"""
import logging
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from fastapi.responses import HTMLResponse

from api.routes import router
from app.core.config import get_settings

# Configure logging to provide visibility into application flow
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

settings = get_settings()
app = FastAPI(title=settings.app_title)

# Mount static files and templates for the frontend UI
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Include modular API routes
app.include_router(router, prefix="/api")


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    """
    Serves the main dashboard user interface.
    """
    return templates.TemplateResponse("index.html", {
        "request": request,
        "title": settings.app_title
    })
