# The FinePrint web page as one container (Render free web service, or any Docker host).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/uv
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/app/.venv/bin:$PATH \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
WORKDIR /home/user/app

COPY --chown=user pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra web --no-install-project
COPY --chown=user fineprint ./fineprint
RUN uv sync --locked --no-dev --extra web

EXPOSE 7860
# The port comes from $PORT when the host sets it (Render does), else 7860.
CMD ["fineprint", "serve", "--host", "0.0.0.0"]
