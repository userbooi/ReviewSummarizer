# Backend image for Docker hosts (Cloud Run, Railway, Fly.io, a VM, ...).
# The Hugging Face Space uses deploy/hf-space instead, because Docker Spaces need a paid plan.
FROM python:3.13-slim

# run as a normal user with a home folder, so the Hugging Face cache is writable
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only PyTorch first: the default Linux wheel pulls in several GB of GPU libraries.
# The pinned torch==2.16.0 in requirements.txt is then already satisfied by 2.16.0+cpu.
RUN pip install --no-cache-dir --user torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Download the model during the build, so a cold start doesn't wait for 1.8 GB
ARG SUMMARIZER_PATH=userboiboi/verdikt-primera
ENV SUMMARIZER_PATH=$SUMMARIZER_PATH
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('$SUMMARIZER_PATH')"

COPY --chown=user app ./app

# serves on 7860; map it to the port your host expects
EXPOSE 7860
CMD ["fastapi", "run", "app/main.py", "--host", "0.0.0.0", "--port", "7860"]
