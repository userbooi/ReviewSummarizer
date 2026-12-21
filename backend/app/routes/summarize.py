from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status, Depends, Request

from .. import schemas
from ..dependancies import summarizerDep

route = APIRouter(prefix="/summarize", tags=["Summarization"])

@route.post("", response_model=schemas.SummarizeResponse, status_code=status.HTTP_200_OK)
def summarize(request: Request, summarize_request: schemas.SummarizeCreate, summarizer: summarizerDep):
    texts, business_name = summarize_request.texts, summarize_request.business_name
    summary = summarizer.summarize(texts)
    
    return schemas.SummarizeResponse(
        business_name=business_name,
        review_count=len(texts),
        summary=summary
    )