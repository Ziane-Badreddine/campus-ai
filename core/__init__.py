"""Core orchestration layer: LLM abstraction, prompts, conversation, and agent."""

from core.agent import CampusAgent, run_agent
from core.conversation import ConversationManager
from core.llm import GroqLLMClient, LLMClient, LLMResponse, ToolCall, generate, get_llm_client
from core.prompts import AGENT_PROMPT_VERSION, build_system_prompt

__all__ = [
    "AGENT_PROMPT_VERSION",
    "CampusAgent",
    "ConversationManager",
    "GroqLLMClient",
    "LLMClient",
    "LLMResponse",
    "ToolCall",
    "build_system_prompt",
    "generate",
    "get_llm_client",
    "run_agent",
]
