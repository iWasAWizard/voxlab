FROM python:3.13-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VOXLAB_DATA_DIR=/data \
    VOXLAB_MODELS_DIR=/models

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 sox git \
    && rm -rf /var/lib/apt/lists/*

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
RUN pip install torch torchaudio torchvision --index-url ${TORCH_INDEX} \
    && pip freeze | grep -iE '^(torch|torchaudio|torchvision)==' > /etc/pip-torch-constraints.txt \
    && cat /etc/pip-torch-constraints.txt

WORKDIR /app
COPY requirements.txt .
# diffq (pulled in by audio-separator) ships only as source with a C extension, so a compiler
# is needed for this one step. It's removed again in the same layer to keep the image lean.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && pip install -r requirements.txt -c /etc/pip-torch-constraints.txt \
    && apt-get purge -y --auto-remove build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -c "import torch, torchvision, torchaudio; from transformers import AutoProcessor; import qwen_tts; \
print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| torchaudio', torchaudio.__version__)"

COPY app ./app

EXPOSE 7860 10220
VOLUME ["/data", "/models"]

HEALTHCHECK --interval=60s --timeout=10s --start-period=180s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/meta', timeout=8)"

CMD ["python", "-m", "app.main"]
