from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .services.summarizer import Summarizer
from .routes.summarize import route as summarize_route

settings = get_settings()

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.summarizer = Summarizer(settings.summarizer_path)
    yield

app = FastAPI(title=settings.app_name, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(prefix="/api/v1", router=summarize_route)

@app.get("/health")
def health():
    return {"status": "ok"}
