#!/usr/bin/env bash

FLUVIAL_VERSION=$(git describe --tags --long)
FLUVIAL_VERSION=0.1.0

podman build \
       --build-arg FLUVIAL_VERSION=${FLUVIAL_VERSION} \
       -t fluvial .
