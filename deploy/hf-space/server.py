"""Entry point for the Hugging Face Space (Gradio SDK on ZeroGPU hardware).

ZeroGPU only supports Gradio apps, and attaches a GPU only while a function decorated with
@spaces.GPU runs. So this file exposes the summarizer as one Gradio endpoint, "/summarize",
which the frontend calls with the @gradio/client package. It reuses the backend's code from
the app/ package (uploaded next to this file): its settings, request limits and Summarizer.
"""
import os

import spaces  # import before torch: on ZeroGPU it sets up CUDA for the decorated functions
import gradio as gr
import torch
from pydantic import ValidationError

from app.config import get_settings
from app.schemas import SummarizeCreate
from app.services.summarizer import Summarizer

# ZeroGPU wants the model on "cuda" when the app starts; it's only really on a GPU inside
# @spaces.GPU functions. Anywhere else without a GPU (e.g. testing locally) use the CPU.
on_zero_gpu = os.environ.get("SPACES_ZERO_GPU") is not None
device = "cuda" if on_zero_gpu or torch.cuda.is_available() else "cpu"
summarizer = Summarizer(get_settings().summarizer_path, device=device)


@spaces.GPU(duration=15)  # a summary takes a few seconds on the GPU; a shorter limit uses less of each visitor's allowance and queues sooner
def generate(texts: list[str]) -> str:
    return summarizer.summarize(texts)


def summarize(texts: list[str]) -> dict:
    # check the request before asking for a GPU, with the same limits as the FastAPI backend
    try:
        request = SummarizeCreate(texts=texts, business_name="")
    except ValidationError as e:
        problem = e.errors()[0]
        where = ".".join(str(part) for part in problem["loc"])
        raise gr.Error(f"{where}: {problem['msg']}")
    return {"review_count": len(request.texts), "summary": generate(request.texts)}


demo = gr.Interface(
    fn=summarize,
    inputs=gr.JSON(
        label="Reviews",
        value=[
            "Great coffee and the staff are lovely.",
            "Waited 20 minutes and my order was still wrong.",
            "Clean store, fresh bagels, fast service in the morning.",
        ],
    ),
    outputs=gr.JSON(label="Summary"),
    title="Verdikt API",
    description="Summarizes a list of customer reviews (1–45, up to 5,000 characters each) into one verdict.",
    api_name="summarize",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
