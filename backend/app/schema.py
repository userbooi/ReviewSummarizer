from pydantic import BaseModel, ConfigDict, Field

class SummarizeCreate(SummarizeBase):
    texts: list[str]
    business_name: str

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
    business_name: str
    review_count: int
    summary: str

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "business_name": "Super Duper Awesome Inc.",
                "review_count": 3,
                "summary": "The product recieves mixed reviews, with some praising its quality and packaging"
                           ", while others warn about its poor customer service."
            }
        }
    )
