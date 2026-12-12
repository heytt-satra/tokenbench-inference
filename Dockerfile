FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TB_MODEL_DIR=/opt/model HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
WORKDIR /opt/tokenbench
COPY MODEL-LICENSE.txt MODEL-NOTICE.md /opt/licenses/
COPY requirements-linux.txt .
RUN pip install --no-cache-dir -c requirements-linux.txt torch==2.8.0 --extra-index-url https://download.pytorch.org/whl/cpu
COPY src/tokenbench/assets.py src/tokenbench/model-lock.json /opt/fetch/
RUN python /opt/fetch/assets.py /opt/model && chmod -R a+rX /opt/model
COPY pyproject.toml .
COPY src src
RUN pip wheel --no-deps -w /opt/wheels . && pip install --no-cache-dir -c requirements-linux.txt /opt/wheels/*.whl
RUN useradd --create-home --uid 10001 server
USER server
EXPOSE 8000
CMD ["uvicorn","tokenbench.api:app","--host","0.0.0.0","--port","8000","--no-access-log"]

FROM runtime AS test
USER root
COPY tests tests
RUN pip install --no-cache-dir -c requirements-linux.txt pytest ruff
USER server
RUN ruff check --no-cache src tests && python -m pytest -q -p no:cacheprovider
