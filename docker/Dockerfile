FROM ghcr.io/prefix-dev/pixi:latest AS build

WORKDIR /app

ARG FLUVIAL_VERSION
ENV SETUPTOOLS_SCM_PRETEND_VERSION_FOR_FLUVIAL=${FLUVIAL_VERSION}

COPY ../src/ /app/src/
COPY ../pyproject.toml .
COPY ../pixi.lock .
RUN pixi install

RUN printf '#!/bin/sh\n%s\nexec "$@"' "$(pixi shell-hook)" > /entrypoint.sh
RUN chmod +x /entrypoint.sh

FROM ubuntu:22.04 AS prod
COPY --from=build /app/.pixi/envs/default /app/.pixi/envs/default
COPY --from=build /entrypoint.sh /entrypoint.sh
WORKDIR /app

ENTRYPOINT ["/bin/bash", "/entrypoint.sh"]
