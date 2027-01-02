FROM mcr.microsoft.com/devcontainers/python:3.12-bookworm

USER root
ENV VIRTUAL_ENV=/opt/paretodynamics
RUN python -m venv "$VIRTUAL_ENV" && chown -R vscode:vscode "$VIRTUAL_ENV"
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
USER vscode
