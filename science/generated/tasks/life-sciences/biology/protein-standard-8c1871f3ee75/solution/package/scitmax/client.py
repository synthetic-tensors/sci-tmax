"""Standard-library client for the task-local scientific lab API."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4


class LabClientError(RuntimeError):
    def __init__(self, code: str, message: str, status: int = 0):
        super().__init__(message)
        self.code = code
        self.status = status


class LabClient:
    def __init__(self, base_url: str | None = None, *, timeout: float = 30.0):
        self.base_url = (base_url or os.environ.get("SCIENCE_LAB_URL", "http://lab:8000")).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, payload: dict | None = None) -> Any:
        body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
        request = Request(self.base_url + path, data=body, method=method, headers={"Content-Type": "application/json"})
        try:
            response = urlopen(request, timeout=self.timeout)
        except HTTPError as exc:
            try:
                result = json.loads(exc.read(1_048_576))
                error = result.get("error", {})
                raise LabClientError(error.get("code", "http_error"), error.get("message", "The lab rejected the request"), exc.code) from exc
            except (ValueError, AttributeError):
                raise LabClientError("http_error", "The lab returned an invalid error response", exc.code) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise LabClientError("transport_error", "The lab service is unavailable", 503) from exc
        with response:
            raw = response.read(8_388_609)
        if len(raw) > 8_388_608:
            raise LabClientError("invalid_response", "The lab response exceeds the client size limit", 503)
        try:
            result = json.loads(raw)
        except ValueError as exc:
            raise LabClientError("invalid_response", "The lab returned invalid JSON", 503) from exc
        if not isinstance(result, dict) or result.get("ok") is not True or "data" not in result:
            raise LabClientError("invalid_response", "The lab returned an invalid response envelope", 503)
        return result["data"]

    def describe(self) -> dict:
        return self._request("GET", "/describe")

    def budget(self) -> dict:
        return self._request("GET", "/budget")

    def history(self) -> dict:
        return self._request("GET", "/history")

    def commit(self, experiments: list[dict], *, hypothesis: str = "", idempotency_key: str | None = None) -> dict:
        return self._request("POST", "/commit", {
            "experiments": experiments,
            "hypothesis": hypothesis,
            "idempotency_key": idempotency_key if idempotency_key is not None else uuid4().hex,
        })

    def run(self, commit_id: str) -> dict:
        return self._request("POST", "/run", {"commit_id": commit_id})

    def results(self, commit_id: str) -> list[dict]:
        result = self._request("GET", "/results?" + urlencode({"commit_id": commit_id}))
        return result["observations"]

    def observe(self, experiments: list[dict], *, hypothesis: str = "", idempotency_key: str | None = None) -> list[dict]:
        commit = self.commit(experiments, hypothesis=hypothesis, idempotency_key=idempotency_key)
        self.run(commit["commit_id"])
        return self.results(commit["commit_id"])

    def finish(self, hashes: dict) -> dict:
        return self._request("POST", "/finish", {"hashes": hashes})
