"""Optional MLflow tracking helpers for Campus AI (T15).

Designed to be shared by Member 1 (RAG) and Member 2 (Agent / Security) under the
same experiment (default: ``campus-ai``). Failures are logged as warnings and never
break the Streamlit app or the agent.
"""

from __future__ import annotations

import logging
import os
import socket
from typing import Any
from urllib.parse import urlparse

import config

logger = logging.getLogger(__name__)


def is_mlflow_enabled() -> bool:
    """Return True when ``MLFLOW_ENABLED`` is set to a truthy value."""
    raw = os.getenv("MLFLOW_ENABLED")
    if raw is None:
        return config.MLFLOW_ENABLED
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _resolve_uri(tracking_uri: str | None = None) -> str:
    return tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or config.MLFLOW_TRACKING_URI


def _resolve_experiment(experiment_name: str | None = None) -> str:
    return experiment_name or os.getenv("MLFLOW_EXPERIMENT_NAME") or config.MLFLOW_EXPERIMENT_NAME


def _is_uri_reachable(uri: str, timeout: float = 0.3) -> bool:
    """Fast fail for unreachable HTTP(S) MLflow servers to avoid UI hangs."""
    parsed = urlparse(uri)
    if parsed.scheme not in ("http", "https"):
        return True
    host = parsed.hostname
    if not host:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _import_mlflow():
    import mlflow

    return mlflow


def _sanitize_params(params: dict[str, Any]) -> dict[str, str]:
    """Convert params to MLflow-safe strings and strip obviously sensitive keys."""
    blocked = ("password", "api_key", "token", "secret")
    clean: dict[str, str] = {}
    for key, value in params.items():
        if any(word in key.lower() for word in blocked):
            continue
        clean[str(key)] = "" if value is None else str(value)[:250]
    return clean


def log_agent_run(
    *,
    prompt_version: str,
    user_role: str,
    provider: str,
    model: str,
    temperature: float,
    require_confirmation: bool,
    latency_ms: float,
    llm_calls: int,
    prompt_tokens: int,
    completion_tokens: int,
    tool_calls: list[dict[str, Any]],
    sources_count: int,
    pending_confirmations_count: int,
    had_error: bool,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    force: bool = False,
) -> str | None:
    """Log one agent interaction run to MLflow. Returns ``run_id`` or ``None``."""
    if not force and not is_mlflow_enabled():
        return None

    tool_errors = sum(1 for c in tool_calls if not c.get("ok", False))
    rbac_denials = sum(1 for c in tool_calls if c.get("error_type") == "authorization")
    confirmations_required = sum(1 for c in tool_calls if c.get("error_type") == "confirmation_required")
    tools_used = ",".join(dict.fromkeys(str(c.get("name", "")) for c in tool_calls if c.get("name"))) or "none"

    params = _sanitize_params(
        {
            "prompt_version": prompt_version,
            "user_role": user_role,
            "llm_provider": provider or config.LLM_PROVIDER,
            "llm_model": model or config.GROQ_MODEL,
            "temperature": temperature,
            "require_confirmation": require_confirmation,
        }
    )
    metrics = {
        "latency_ms": round(float(latency_ms), 2),
        "llm_calls": float(llm_calls),
        "tool_calls_count": float(len(tool_calls)),
        "tool_errors_count": float(tool_errors),
        "rbac_denials_count": float(rbac_denials),
        "confirmations_required_count": float(confirmations_required),
        "pending_confirmations_count": float(pending_confirmations_count),
        "prompt_tokens": float(prompt_tokens),
        "completion_tokens": float(completion_tokens),
        "total_tokens": float(prompt_tokens + completion_tokens),
        "sources_count": float(sources_count),
    }
    tags = {
        "component": "agent",
        "tools_used": tools_used[:250],
        "had_error": str(bool(had_error)),
    }

    uri = _resolve_uri(tracking_uri)
    if not _is_uri_reachable(uri):
        logger.warning("MLflow server unreachable at %s; skipping agent run tracking.", uri)
        return None

    try:
        mlflow = _import_mlflow()
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(_resolve_experiment(experiment_name))
        with mlflow.start_run(run_name=f"agent-{user_role}") as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.set_tags(tags)
            return run.info.run_id
    except Exception:
        logger.warning("MLflow logging failed for agent run; continuing without tracking.", exc_info=True)
        return None


def log_evaluation_run(
    *,
    run_name: str,
    component: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    report: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
) -> str | None:
    """Log an evaluation / benchmark run (with optional JSON report artifact)."""
    uri = _resolve_uri(tracking_uri)
    if not _is_uri_reachable(uri):
        logger.warning("MLflow server unreachable at %s; skipping eval run '%s'.", uri, run_name)
        return None

    try:
        mlflow = _import_mlflow()
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(_resolve_experiment(experiment_name))
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(_sanitize_params(params))
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            all_tags = {"component": component, **(tags or {})}
            mlflow.set_tags({str(k): str(v)[:250] for k, v in all_tags.items()})
            if report is not None:
                mlflow.log_dict(report, "eval_report.json")
            return run.info.run_id
    except Exception:
        logger.warning("MLflow logging failed for eval run '%s'.", run_name, exc_info=True)
        return None
