"""Tests du suivi MLflow optionnel (T15) avec un dossier local temporaire."""

from __future__ import annotations

import mlflow
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from core.agent import CampusAgent
from core.llm import LLMResponse
from database.connection import create_db_engine, init_db
from database.models import User
from database.seed import seed_database
from evaluation.eval_agent import evaluate_security_suite
from evaluation.tracking import log_agent_run, log_evaluation_run


def test_log_agent_run_disabled_by_default(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLED", "false")
    run_id = log_agent_run(
        prompt_version="agent-v1.1",
        user_role="student",
        provider="groq",
        model="test-model",
        temperature=0.2,
        require_confirmation=True,
        latency_ms=10.0,
        llm_calls=1,
        prompt_tokens=10,
        completion_tokens=5,
        tool_calls=[],
        sources_count=0,
        pending_confirmations_count=0,
        had_error=False,
    )
    assert run_id is None


def test_log_agent_run_and_eval_run_to_local_uri(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    run_id = log_agent_run(
        prompt_version="agent-v1.1",
        user_role="student",
        provider="groq",
        model="test-model",
        temperature=0.2,
        require_confirmation=True,
        latency_ms=42.5,
        llm_calls=2,
        prompt_tokens=100,
        completion_tokens=25,
        tool_calls=[
            {"name": "get_my_grades", "ok": True, "error_type": None},
            {"name": "book_room", "ok": False, "error_type": "authorization"},
        ],
        sources_count=1,
        pending_confirmations_count=0,
        had_error=False,
        tracking_uri=uri,
        experiment_name="campus-ai-test",
        force=True,
    )
    assert run_id is not None

    mlflow.set_tracking_uri(uri)
    run = mlflow.get_run(run_id)
    assert run.data.metrics["total_tokens"] == 125.0
    assert run.data.metrics["rbac_denials_count"] == 1.0
    assert run.data.tags["component"] == "agent"

    eval_report = evaluate_security_suite()
    assert eval_report["metrics"]["overall_pass_rate"] == 1.0
    eval_run_id = log_evaluation_run(
        run_name="eval-test",
        component="agent_eval",
        params={"prompt_version": "agent-v1.1", "groq_api_key": "SHOULD_NOT_BE_LOGGED"},
        metrics=eval_report["metrics"],
        report=eval_report,
        tracking_uri=uri,
        experiment_name="campus-ai-test",
    )
    assert eval_run_id is not None
    eval_run = mlflow.get_run(eval_run_id)
    assert "groq_api_key" not in eval_run.data.params
    assert eval_run.data.metrics["rbac_block_rate"] == 1.0


def test_agent_hooks_mlflow_when_enabled(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_ENABLED", "true")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "campus-ai-hook-test")

    class OneShotLLM:
        def generate(self, system: str, user: str) -> str:
            return "Bonjour"

        def chat(self, messages, tools=None, tool_choice="auto"):
            return LLMResponse(
                content="Bonjour",
                model="fake-llm",
                provider="fake",
                prompt_tokens=15,
                completion_tokens=5,
            )

    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    try:
        with Session() as session:
            seed_database(session)
            amina = session.scalar(select(User).where(User.email == "amina.bennani@horizon.example"))
            assert amina is not None
            agent = CampusAgent(llm_client=OneShotLLM(), rag_retrieve=lambda *_, **__: [])
            res = agent.run(amina.to_public_dict(), "Salut", session=session)
            assert res["error"] is False
    finally:
        engine.dispose()

    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["campus-ai-hook-test"])
    assert len(runs) == 1
    assert runs.iloc[0]["metrics.total_tokens"] == 20.0
