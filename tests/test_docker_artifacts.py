"""Regression checks for Docker deployment artifacts (no docker daemon required)."""

from pathlib import Path

import pytest

pytestmark = [pytest.mark.full, pytest.mark.core]

REPO = Path(__file__).resolve().parents[1]


def test_docker_compose_wd_tagger_hydrus_networking():
    text = (REPO / "docker-compose.yml").read_text(encoding="utf-8")
    for needle in (
        "HYDRUS_API_URL=${HYDRUS_API_URL:-http://host.docker.internal:45869}",
        "host.docker.internal:host-gateway",
        "8199:8199",
        "HYDRUS_WEB_URL",
        "./config.yaml:/app/config.yaml:ro",
        "./face_data:/app/face_data",
        "GPU_BACKEND: ${GPU_BACKEND:-cpu}",
        "WD_TAGGER_USE_GPU=${WD_TAGGER_USE_GPU:-}",
        "docker-compose.amd.yml",
    ):
        assert needle in text, f"expected {needle!r} in docker-compose.yml"
    assert 'profiles: ["hydrus-web"]' not in text
    assert "hydrus_net" not in text


def test_docker_compose_amd_overlay_rocm():
    text = (REPO / "docker-compose.amd.yml").read_text(encoding="utf-8")
    for needle in (
        "GPU_BACKEND: rocm",
        "/dev/kfd",
        "/dev/dri",
        "WD_TAGGER_GPU_BACKEND=rocm",
        "VIDEO_GID",
        "RENDER_GID",
        "onnxruntime-migraphx",
    ):
        assert needle in text, f"expected {needle!r} in docker-compose.amd.yml"


def test_dockerfile_non_root_healthcheck():
    text = (REPO / "Dockerfile").read_text(encoding="utf-8")
    for needle in (
        "USER tagger",
        "HEALTHCHECK",
        "/api/app/status",
        "python:3.11-slim",
    ):
        assert needle in text, f"expected {needle!r} in Dockerfile"


def test_dockerfile_face_deps_and_libs():
    text = (REPO / "Dockerfile").read_text(encoding="utf-8")
    for needle in (
        '".[face]"',
        "libxcb1",
        "opencv-python",
        "GPU_BACKEND",
        "onnxruntime-migraphx",
    ):
        assert needle in text, f"expected {needle!r} in Dockerfile"


def test_dockerignore_excludes_secrets_and_tests():
    text = (REPO / ".dockerignore").read_text(encoding="utf-8")
    for needle in (
        "config.yaml",
        "config.yaml.bak",
        "face_embeddings.db",
        "face_data/",
        "hydrustagger/",
        "tests/",
        ".venv/",
    ):
        assert needle in text, f"expected {needle!r} in .dockerignore"


def test_docker_smoke_script_probes_tagger_only():
    path = REPO / "scripts" / "docker_smoke.sh"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "/api/app/status" in text
    assert "HYDRUS_WEB_URL" not in text
