from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

# one review: not empty, and capped so a public endpoint can't be sent huge texts
# (the model only reads the first 4,096 tokens of all reviews combined anyway)
Review = Annotated[str, Field(min_length=1, max_length=5000)]

class SummarizeCreate(BaseModel):
    texts: list[Review] = Field(min_length=1, max_length=45, description="list of reviews sent by client")
    business_name: str = Field(description="name of the business for which the reviews are being summarized")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "texts": [
                    "The product was excellent and exceeded my expectations.",
                    "I had a terrible experience with the customer service.",
                    "The delivery was prompt and the packaging was secure.",
                ],
                "business_name": "Super Duper Awesome Inc.",
            }
        }
    )

class SummarizeResponse(BaseModel):
    business_name: str = Field(description="name of the business for which the reviews were summarized")
    review_count: int = Field(description="number of reviews that were summarized")
    summary: str = Field(description="the summarized review text")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "business_name": "Super Duper Awesome Inc.",
                "review_count": 3,
                "summary": "The product receives mixed reviews, with some praising its quality and packaging"
                           ", while others warn about its poor customer service."
            }
        }
    )
