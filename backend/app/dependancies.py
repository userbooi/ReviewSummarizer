from fastapi import Request, Depends
from .services.summarizer import Summarizer
from typing import Annotated

def get_summarizer(request: Request) -> Summarizer:
    return request.app.state.summarizer

summarizerDep = Annotated[Summarizer, Depends(get_summarizer)]
