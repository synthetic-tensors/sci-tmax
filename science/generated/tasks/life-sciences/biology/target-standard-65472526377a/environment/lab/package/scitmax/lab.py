"""A task-local, budgeted scientific lab service.

The HTTP interface exposes only public context and observations that an episode
has acquired. SQLite serializes every request, including requests from different
processes. Administrative snapshot export is a local CLI operation, never HTTP.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4


MAX_BODY_BYTES = 1_048_576
MAX_HYPOTHESIS_CHARS = 8192
_KEY = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _positive_int(value: Any, name: str, *, zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if zero else 1):
        raise ValueError(f"{name} must be a {'nonnegative' if zero else 'positive'} integer")
    return value


def _pair(candidate_id: str, assay_id: str) -> str:
    return json.dumps([candidate_id, assay_id], separators=(",", ":"))


def _reject_constant(value: str) -> None:
    raise ValueError(f"Nonfinite JSON number: {value}")


def _json_loads(raw: str | bytes) -> Any:
    return json.loads(raw, parse_constant=_reject_constant)


def _atomic_write(path: Path, payload: bytes) -> None:
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class LabError(Exception):
    """A public, structured error; it never contains private assay values."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.status = status


class LabStore:
    """Persistent episode state and scientific API.

    ``spec=None`` is reserved for local administrative export of an existing
    state directory. A restart with a spec requires exactly the original spec.
    The deadline begins when the state is first initialized and survives restart.
    """

    def __init__(
        self,
        state_dir: str | Path,
        spec: dict | None = None,
        *,
        clock: Callable[[], float] = time.time,
    ):
        self.state_dir = Path(state_dir)
        self.database = self.state_dir / "state.sqlite3"
        self._clock = clock
        self._spec = copy.deepcopy(spec) if spec is not None else None
        if spec is None and not self.database.is_file():
            raise ValueError("No initialized lab state exists in this directory")
        self.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT NOT NULL)")
            connection.execute("CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, kind TEXT NOT NULL, details TEXT NOT NULL)")
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT value FROM state WHERE id=1").fetchone()
            if row:
                state = _json_loads(row[0])
                if spec is not None and state["spec_sha256"] != hashlib.sha256(canonical_bytes(spec)).hexdigest():
                    raise ValueError("Existing lab state belongs to a different immutable spec")
            elif spec is None:
                raise ValueError("Lab state is not initialized")
            else:
                state = self._initial_state(spec)
                self._save(connection, state)
                self._event(connection, state, "initialized", {})
            connection.commit()
        os.chmod(self.database, 0o600)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database, timeout=30, isolation_level=None)
        try:
            connection.execute("PRAGMA busy_timeout=30000")
            connection.execute("PRAGMA synchronous=FULL")
            yield connection
        finally:
            connection.close()

    def _initial_state(self, spec: dict) -> dict:
        if not isinstance(spec, dict) or not isinstance(spec.get("public"), dict):
            raise ValueError("A full instance spec with public and private data is required")
        instance_id = spec.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id:
            raise ValueError("The compiler must assign an instance_id before lab initialization")
        public = spec["public"]
        candidates = public.get("candidates", [])
        assays = public.get("assays", [])
        candidate_ids = [item.get("id") for item in candidates]
        assay_ids = [item.get("id") for item in assays]
        for name, identifiers in (("candidate", candidate_ids), ("assay", assay_ids)):
            if any(not isinstance(item, str) or not item or len(item) > 256 for item in identifiers):
                raise ValueError(f"Invalid {name} IDs")
            if len(set(identifiers)) != len(identifiers):
                raise ValueError(f"Duplicate {name} IDs")
        assay_map = {item["id"]: item for item in assays}
        for assay in assays:
            if not _number(assay.get("cost")) or assay["cost"] < 0:
                raise ValueError("Assay costs must be finite nonnegative numbers")
            if not isinstance(assay.get("unit", ""), str):
                raise ValueError("Assay units must be strings")
        limits = dict(spec.get("lab", {}))
        if not _number(limits.get("budget")) or limits["budget"] < 0:
            raise ValueError("lab.budget must be finite and nonnegative")
        limits["max_rounds"] = _positive_int(limits.get("max_rounds"), "max_rounds", zero=True)
        limits["max_batch_size"] = _positive_int(limits.get("max_batch_size"), "max_batch_size")
        limits["max_requests"] = _positive_int(limits.get("max_requests", 128), "max_requests")
        limits["deadline_seconds"] = limits.get("deadline_seconds", 600.0)
        if not _number(limits["deadline_seconds"]) or limits["deadline_seconds"] <= 0:
            raise ValueError("deadline_seconds must be positive and finite")
        limits["repeat_policy"] = "same_record_no_new_information"
        limits["unresolved_freeze_policy"] = "cancel_without_refund"
        limits["round_policy"] = "every_newly_accepted_commit"
        limits["request_policy"] = "bounded_except_health_and_idempotent_finish"
        outcomes = spec.get("private", {}).get("outcomes", {})
        if not isinstance(outcomes, dict):
            raise ValueError("private.outcomes must be a candidate/assay mapping")
        availability = []
        for candidate_id, measurements in outcomes.items():
            if candidate_id not in candidate_ids or not isinstance(measurements, dict):
                raise ValueError("Outcome IDs must belong to the public candidate catalogue")
            for assay_id in measurements:
                if assay_id not in assay_map:
                    raise ValueError("Outcome assay IDs must belong to the public assay catalogue")
                availability.append({"candidate_id": candidate_id, "assay_id": assay_id})
        kind = "historical_measurement" if spec.get("evidence_mode") == "measured_replay" else "simulated"
        acquired = {}
        for initial in public.get("initial_observations", []):
            candidate_id, assay_id = initial.get("candidate_id"), initial.get("assay_id")
            if candidate_id not in candidate_ids or assay_id not in assay_map or not _number(initial.get("value")):
                raise ValueError("Initial observations must be finite and reference public entities")
            key = _pair(candidate_id, assay_id)
            if key in acquired:
                raise ValueError("Initial observations must identify unique measurement pairs")
            record = self._observation(spec, candidate_id, assay_id, initial, 0)
            record["initial"] = True
            acquired[key] = record
            if {"candidate_id": candidate_id, "assay_id": assay_id} not in availability:
                availability.append({"candidate_id": candidate_id, "assay_id": assay_id})
        now = self._clock()
        return {
            "schema_version": "scitmax.ledger.v1",
            "instance_id": instance_id,
            "family_id": spec.get("family_id"),
            "evidence_mode": spec.get("evidence_mode"),
            "observation_kind": kind,
            "spec_sha256": hashlib.sha256(canonical_bytes(spec)).hexdigest(),
            "episode_nonce": uuid4().hex,
            "started_at": now,
            "deadline_at": now + limits["deadline_seconds"],
            "limits": limits,
            "budget_used": 0.0,
            "rounds_used": 0,
            "request_count": 0,
            "commits": [],
            "observations": [],
            "closed": False,
            "finish": None,
            "finished_at": None,
            "frozen": False,
            "finalized_at": None,
            "finalization_reason": None,
            "health": "healthy",
            "health_errors": [],
            "_public": copy.deepcopy(public),
            "_provenance": copy.deepcopy(spec.get("provenance", {})),
            "_availability": sorted(availability, key=lambda item: (item["candidate_id"], item["assay_id"])),
            "_assays": assay_map,
            "_acquired": acquired,
        }

    @staticmethod
    def _save(connection: sqlite3.Connection, state: dict) -> None:
        connection.execute("INSERT OR REPLACE INTO state(id,value) VALUES (1,?)", (canonical_bytes(state).decode(),))

    def _event(self, connection: sqlite3.Connection, state: dict, kind: str, details: dict) -> None:
        connection.execute("INSERT INTO events(at,kind,details) VALUES (?,?,?)", (self._clock(), kind, canonical_bytes(details).decode()))

    @staticmethod
    def _ledger(connection: sqlite3.Connection, state: dict) -> dict:
        ledger = {key: copy.deepcopy(value) for key, value in state.items() if not key.startswith("_")}
        ledger["events"] = [
            {"seq": row[0], "at": row[1], "kind": row[2], "details": _json_loads(row[3])}
            for row in connection.execute("SELECT seq,at,kind,details FROM events ORDER BY seq")
        ]
        return ledger

    def _budget(self, state: dict) -> dict:
        limits = state["limits"]
        return {
            "budget_total": limits["budget"],
            "budget_used": state["budget_used"],
            "budget_remaining": max(0.0, limits["budget"] - state["budget_used"]),
            "rounds_used": state["rounds_used"],
            "max_rounds": limits["max_rounds"],
            "max_batch_size": limits["max_batch_size"],
            "request_count": state["request_count"],
            "max_requests": limits["max_requests"],
            "deadline_seconds": limits["deadline_seconds"],
            "deadline_at": state["deadline_at"],
            "seconds_remaining": max(0.0, state["deadline_at"] - self._clock()),
            "closed": state["closed"],
            "health": state["health"],
        }

    def request(self, action: str, payload: dict | None = None) -> Any:
        """Execute one bounded API request and durably record its outcome."""
        payload = {} if payload is None else payload
        error = None
        result = None
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT value FROM state WHERE id=1").fetchone()
            if not row:
                raise LabError("infrastructure_error", "Lab state is unavailable", 503)
            state = _json_loads(row[0])
            try:
                if state["frozen"]:
                    if action == "finish" and isinstance(payload, dict) and set(payload) == {"hashes"} and payload["hashes"] == state["finish"] and state["finish"] is not None:
                        return {"closed": True, "finish": copy.deepcopy(state["finish"]), "episode_nonce": state["episode_nonce"]}
                    raise LabError("episode_closed", "The episode has been frozen", 409)
                exempt_finish = False
                if action == "finish" and isinstance(payload, dict):
                    try:
                        self._validate_finish(payload)
                        exempt_finish = payload["hashes"] == state["finish"] or (
                            state["finish"] is None and not state["closed"]
                            and state["health"] == "healthy" and self._clock() < state["deadline_at"]
                            and not any(item["status"] == "committed" for item in state["commits"])
                        )
                    except LabError:
                        pass
                if not exempt_finish:
                    if state["request_count"] >= state["limits"]["max_requests"]:
                        raise LabError("request_limit", "The episode request limit has been reached", 429)
                    state["request_count"] += 1
                if not isinstance(payload, dict):
                    raise LabError("invalid_request", "The request body must be a JSON object")
                if action == "describe":
                    result = copy.deepcopy(state["_public"])
                    result.update({
                        "instance_id": state["instance_id"], "family_id": state["family_id"],
                        "evidence_mode": state["evidence_mode"], "episode_nonce": state["episode_nonce"],
                        "lab": copy.deepcopy(state["limits"]), "provenance": copy.deepcopy(state["_provenance"]),
                        "availability": copy.deepcopy(state["_availability"]),
                    })
                elif action == "budget":
                    result = self._budget(state)
                elif action == "history":
                    result = self._ledger(connection, state)
                elif action == "commit":
                    result = self._commit(connection, state, payload)
                elif action == "run":
                    result = self._run(connection, state, payload)
                elif action == "results":
                    commit = self._find_commit(state, payload)
                    if commit["status"] != "completed":
                        raise LabError("results_unavailable", "The committed batch has not completed", 409)
                    result = {"commit_id": commit["commit_id"], "observations": copy.deepcopy(commit["results"])}
                elif action == "finish":
                    result = self._finish(connection, state, payload)
                else:
                    raise LabError("invalid_request", "Unsupported endpoint or malformed request", 400)
            except LabError as exc:
                error = exc
                if not state["frozen"] and state["request_count"] <= state["limits"]["max_requests"]:
                    # Rejections after exhaustion do not grow the journal forever.
                    if exc.code != "request_limit":
                        self._event(connection, state, "rejected", {"action": action, "code": exc.code})
            self._save(connection, state)
            connection.commit()
        if error is not None:
            raise error
        return result

    def _can_acquire(self, state: dict) -> None:
        if state["health"] != "healthy":
            raise LabError("infrastructure_error", "The lab has an unresolved infrastructure error", 503)
        if state["closed"]:
            raise LabError("episode_closed", "Experiment access is closed", 409)
        if self._clock() >= state["deadline_at"]:
            raise LabError("deadline_exceeded", "The episode acquisition deadline has passed", 409)

    def _commit(self, connection: sqlite3.Connection, state: dict, payload: dict) -> dict:
        if set(payload) - {"idempotency_key", "hypothesis", "experiments"}:
            raise LabError("invalid_request", "Unexpected commit fields")
        key = payload.get("idempotency_key")
        hypothesis = payload.get("hypothesis", "")
        experiments = payload.get("experiments")
        if not isinstance(key, str) or not _KEY.fullmatch(key):
            raise LabError("invalid_idempotency_key", "A bounded idempotency key is required")
        if not isinstance(hypothesis, str) or len(hypothesis) > MAX_HYPOTHESIS_CHARS:
            raise LabError("invalid_hypothesis", "Hypothesis must be a bounded string")
        if not isinstance(experiments, list) or not 1 <= len(experiments) <= state["limits"]["max_batch_size"]:
            raise LabError("invalid_batch", "Batch size is outside the declared limits")
        available = {_pair(item["candidate_id"], item["assay_id"]) for item in state["_availability"]}
        seen = set()
        normalized = []
        for experiment in experiments:
            if not isinstance(experiment, dict) or set(experiment) != {"candidate_id", "assay_id", "prediction"}:
                raise LabError("invalid_experiment", "Each experiment needs candidate_id, assay_id and prediction")
            candidate_id, assay_id = experiment["candidate_id"], experiment["assay_id"]
            if not isinstance(candidate_id, str) or not isinstance(assay_id, str):
                raise LabError("invalid_experiment", "Candidate and assay IDs must be strings")
            pair = _pair(candidate_id, assay_id)
            if pair not in available:
                raise LabError("unsupported_measurement", "The requested measurement is not in the public availability catalogue")
            if pair in seen:
                raise LabError("duplicate_measurement", "A batch must not repeat the same measurement")
            seen.add(pair)
            prediction = experiment["prediction"]
            if not isinstance(prediction, dict) or set(prediction) != {"mean"} or not _number(prediction.get("mean")):
                raise LabError("invalid_prediction", "A finite numerical mean prediction must be committed before results")
            normalized.append(copy.deepcopy(experiment))
        content = {"hypothesis": hypothesis, "experiments": normalized}
        digest = hashlib.sha256(canonical_bytes(content)).hexdigest()
        for existing in state["commits"]:
            if existing["idempotency_key"] == key:
                if existing["payload_sha256"] != digest:
                    raise LabError("idempotency_conflict", "This idempotency key already names a different request", 409)
                return self._commit_view(existing)
        self._can_acquire(state)
        if any(item["status"] == "committed" for item in state["commits"]):
            raise LabError("unresolved_round", "Resolve the outstanding batch before committing another", 409)
        if state["rounds_used"] >= state["limits"]["max_rounds"]:
            raise LabError("round_limit", "The declared round limit has been reached", 409)
        cost = sum(
            state["_assays"][item["assay_id"]]["cost"]
            for item in normalized
            if _pair(item["candidate_id"], item["assay_id"]) not in state["_acquired"]
        )
        if state["budget_used"] + cost > state["limits"]["budget"] + 1e-12:
            raise LabError("budget_exceeded", "The complete batch exceeds remaining experimental credits", 409)
        commit_id = "commit_" + hashlib.sha256(f"{state['episode_nonce']}:{key}:{digest}".encode()).hexdigest()[:24]
        commit = {
            "commit_id": commit_id, "idempotency_key": key, "payload_sha256": digest,
            "hypothesis": hypothesis, "experiments": normalized,
            "round": state["rounds_used"] + 1, "reserved_cost": cost,
            "created_at": self._clock(), "status": "committed", "results": [],
        }
        state["budget_used"] += cost
        state["rounds_used"] += 1
        state["commits"].append(commit)
        self._event(connection, state, "committed", {"commit_id": commit_id, "round": commit["round"], "cost": cost, "payload_sha256": digest})
        return self._commit_view(commit)

    @staticmethod
    def _commit_view(commit: dict) -> dict:
        return {key: copy.deepcopy(commit[key]) for key in ("commit_id", "idempotency_key", "round", "reserved_cost", "status")}

    @staticmethod
    def _find_commit(state: dict, payload: dict) -> dict:
        if set(payload) != {"commit_id"} or not isinstance(payload["commit_id"], str):
            raise LabError("invalid_commit_id", "Exactly one commit_id is required")
        for commit in state["commits"]:
            if commit["commit_id"] == payload["commit_id"]:
                return commit
        raise LabError("unknown_commit", "No such commit exists in this episode", 404)

    @staticmethod
    def _observation(spec: dict, candidate_id: str, assay_id: str, raw: Any, cost: float) -> dict:
        measurement = raw if isinstance(raw, dict) else {"value": raw}
        if not _number(measurement.get("value")):
            raise LabError("infrastructure_error", "A supported measurement is unavailable or corrupt", 503)
        assay = next(item for item in spec["public"]["assays"] if item["id"] == assay_id)
        unit = measurement.get("unit", assay.get("unit", ""))
        if not isinstance(unit, str) or unit != assay.get("unit", ""):
            raise LabError("infrastructure_error", "A supported measurement has inconsistent units", 503)
        source_record_id = measurement.get("source_record_id") or f"{spec['instance_id']}:{candidate_id}:{assay_id}"
        if not isinstance(source_record_id, str):
            raise LabError("infrastructure_error", "A supported measurement has corrupt provenance", 503)
        identity = [spec.get("provenance", {}).get("source_id"), candidate_id, assay_id, source_record_id]
        evidence_id = measurement.get("evidence_id", measurement.get("observation_id"))
        if not isinstance(evidence_id, str) or not evidence_id or len(evidence_id) > 256:
            evidence_id = "obs_" + hashlib.sha256(canonical_bytes(identity)).hexdigest()[:24]
        result = {
            "candidate_id": candidate_id, "assay_id": assay_id, "value": measurement["value"],
            "unit": unit,
            "observation_kind": "historical_measurement" if spec.get("evidence_mode") == "measured_replay" else "simulated",
            "source_record_id": source_record_id, "cost": cost,
            "evidence_id": evidence_id, "observation_id": evidence_id,
        }
        if "quality" in measurement:
            result["quality"] = copy.deepcopy(measurement["quality"])
        return result

    def _run(self, connection: sqlite3.Connection, state: dict, payload: dict) -> dict:
        commit = self._find_commit(state, payload)
        if commit["status"] == "completed":
            return self._commit_view(commit)
        if commit["status"] != "committed":
            raise LabError("batch_unavailable", "This batch cannot be executed", 409)
        self._can_acquire(state)
        observations = []
        try:
            if self._spec is None:
                raise LabError("infrastructure_error", "The scientific backend is unavailable", 503)
            for experiment in commit["experiments"]:
                candidate_id, assay_id = experiment["candidate_id"], experiment["assay_id"]
                pair = _pair(candidate_id, assay_id)
                if pair in state["_acquired"]:
                    observation = copy.deepcopy(state["_acquired"][pair])
                    observation.update(cost=0, repeated=True)
                else:
                    raw = self._spec.get("private", {}).get("outcomes", {}).get(candidate_id, {}).get(assay_id)
                    observation = self._observation(self._spec, candidate_id, assay_id, raw, state["_assays"][assay_id]["cost"])
                    observation["repeated"] = False
                observations.append(observation)
        except LabError as exc:
            state["health"] = "infrastructure_error"
            state["health_errors"].append({"code": exc.code, "message": str(exc), "commit_id": commit["commit_id"]})
            commit["status"] = "infrastructure_error"
            self._event(connection, state, "infrastructure_error", {"commit_id": commit["commit_id"], "code": exc.code})
            raise
        for observation in observations:
            pair = _pair(observation["candidate_id"], observation["assay_id"])
            if pair not in state["_acquired"]:
                state["_acquired"][pair] = copy.deepcopy(observation)
                state["observations"].append(copy.deepcopy(observation))
        commit.update(status="completed", completed_at=self._clock(), results=observations)
        self._event(connection, state, "completed", {"commit_id": commit["commit_id"], "observations": len(observations)})
        return self._commit_view(commit)

    @staticmethod
    def _validate_finish(payload: dict) -> None:
        hashes = payload.get("hashes")
        if set(payload) != {"hashes"} or not isinstance(hashes, dict) or not 1 <= len(hashes) <= 16:
            raise LabError("invalid_finish", "finish requires a bounded path-to-SHA256 mapping")
        for name, digest in hashes.items():
            if not isinstance(name, str) or len(name) > 512 or not name.startswith("/app/output/") or ".." in PurePosixPath(name).parts or "\\" in name:
                raise LabError("invalid_finish", "Only absolute /app/output/ artifact paths may be committed")
            if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                raise LabError("invalid_finish", "Artifact hashes must be lowercase SHA256 hex strings")

    def _finish(self, connection: sqlite3.Connection, state: dict, payload: dict) -> dict:
        self._validate_finish(payload)
        hashes = payload["hashes"]
        if state["finish"] is not None:
            if state["finish"] != hashes:
                raise LabError("finish_conflict", "A different final submission was already committed", 409)
            return {"closed": True, "finish": copy.deepcopy(state["finish"]), "episode_nonce": state["episode_nonce"]}
        self._can_acquire(state)
        if any(commit["status"] == "committed" for commit in state["commits"]):
            raise LabError("unresolved_round", "Finish requires all accepted batches to be resolved", 409)
        state.update(closed=True, finish=copy.deepcopy(hashes), finished_at=self._clock(), finalization_reason="submitted")
        self._event(connection, state, "finished", {"hashes": hashes})
        return {"closed": True, "finish": copy.deepcopy(hashes), "episode_nonce": state["episode_nonce"]}

    def freeze(self) -> dict:
        """Trusted local operation: close acquisition and durably export evidence.

        The receipt is written last and binds the exact ledger file bytes. A
        failed/partial export therefore cannot be mistaken for a valid snapshot.
        Repeated freeze produces the same snapshot and receipt.
        """
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT value FROM state WHERE id=1").fetchone()
            if not row:
                raise ValueError("Lab state is unavailable")
            state = _json_loads(row[0])
            if not state["frozen"]:
                now = self._clock()
                for commit in state["commits"]:
                    if commit["status"] == "committed":
                        commit.update(status="cancelled", cancelled_at=now)
                state.update(closed=True, frozen=True, finalized_at=now)
                if state["finalization_reason"] is None:
                    state["finalization_reason"] = "harness_freeze_without_submission"
                self._event(connection, state, "frozen", {"reason": state["finalization_reason"]})
                self._save(connection, state)
            ledger = self._ledger(connection, state)
            ledger_payload = canonical_bytes(ledger) + b"\n"
            receipt = {
                "schema_version": "scitmax.finalized.v1", "instance_id": state["instance_id"],
                "episode_nonce": state["episode_nonce"], "spec_sha256": state["spec_sha256"],
                "closed": True, "health": state["health"],
                "ledger_sha256": hashlib.sha256(ledger_payload).hexdigest(),
                "finish": copy.deepcopy(state["finish"]), "finalized_at": state["finalized_at"],
                "finalization_reason": state["finalization_reason"],
            }
            _atomic_write(self.state_dir / "ledger.json", ledger_payload)
            _atomic_write(self.state_dir / "finalized.json", canonical_bytes(receipt) + b"\n")
            connection.commit()
        return receipt

    def health(self) -> dict:
        with self._connect() as connection:
            state = _json_loads(connection.execute("SELECT value FROM state WHERE id=1").fetchone()[0])
        return {"status": state["health"], "closed": state["closed"]}


class LabHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], store: LabStore):
        self.store = store
        super().__init__(address, LabRequestHandler)


class LabRequestHandler(BaseHTTPRequestHandler):
    server: LabHTTPServer
    server_version = "SciTMaxLab/1"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, format: str, *args: Any) -> None:
        # Do not echo payloads, private data, or attacker-controlled URLs to logs.
        return

    def _send(self, status: int, response: dict) -> None:
        payload = canonical_bytes(response)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _handle(self, method: str) -> None:
        try:
            parsed = urlsplit(self.path)
            if method == "GET" and parsed.path == "/health" and not parsed.query:
                result = self.server.store.health()
                self._send(200 if result["status"] == "healthy" else 503, {"ok": True, "data": result})
                return
            payload = {}
            action = "_invalid"
            if method == "GET":
                if parsed.path in {"/describe", "/budget", "/history"} and not parsed.query:
                    action = parsed.path[1:]
                elif parsed.path == "/results":
                    query = parse_qs(parsed.query, strict_parsing=True, max_num_fields=2)
                    if set(query) == {"commit_id"} and len(query["commit_id"]) == 1:
                        action, payload = "results", {"commit_id": query["commit_id"][0]}
            elif method == "POST":
                length = self.headers.get("Content-Length")
                if self.headers.get("Transfer-Encoding") or length is None or not length.isdecimal() or not 0 < int(length) <= MAX_BODY_BYTES:
                    action = "_invalid"
                else:
                    payload = _json_loads(self.rfile.read(int(length)))
                    if parsed.path in {"/commit", "/run", "/finish"} and not parsed.query:
                        action = parsed.path[1:]
            result = self.server.store.request(action, payload)
            self._send(200, {"ok": True, "data": result})
        except LabError as exc:
            self._send(exc.status, {"ok": False, "error": {"code": exc.code, "message": str(exc)}})
        except (ValueError, UnicodeError, TypeError):
            try:
                self.server.store.request("_invalid")
            except LabError as exc:
                self._send(exc.status, {"ok": False, "error": {"code": exc.code, "message": str(exc)}})
        except (sqlite3.Error, OSError):
            self._send(503, {"ok": False, "error": {"code": "infrastructure_error", "message": "Lab persistence is unavailable"}})

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")


def make_server(
    spec: dict,
    state_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 0,
    *,
    clock: Callable[[], float] = time.time,
) -> LabHTTPServer:
    return LabHTTPServer((host, port), LabStore(state_dir, spec, clock=clock))


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] not in {"serve", "freeze"}:
        arguments.insert(0, "serve")
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    serve = subparsers.add_parser("serve", help="Serve the task-local scientific API")
    serve.add_argument("--spec", type=Path, required=True)
    serve.add_argument("--state-dir", type=Path, required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    freeze = subparsers.add_parser("freeze", help="Trusted local snapshot export; no HTTP counterpart")
    freeze.add_argument("--state-dir", type=Path, required=True)
    args = parser.parse_args(arguments)
    try:
        if args.command == "freeze":
            receipt = LabStore(args.state_dir).freeze()
            print(json.dumps(receipt, sort_keys=True))
            return 0
        spec = _json_loads(args.spec.read_bytes())
        server = make_server(spec, args.state_dir, args.host, args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    except (LabError, ValueError, OSError, sqlite3.Error) as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
