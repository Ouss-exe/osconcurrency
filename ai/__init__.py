"""100% Local Hybrid AI Assistant package for OS Concurrency Visualizer.

Zero external API keys or cloud services: combines a trained pure-Python
Multinomial Naive Bayes intent classifier, a pure-Python BM25 OS knowledge
base, a multi-intent natural-language command parser, a live simulation
diagnostic reasoner, and optional local Ollama / LM Studio auto-discovery with
instant offline fallback.
"""

from __future__ import annotations

from ai.actions import (
    ActionExecutor,
    ActionResult,
    ActionSpec,
    SUPPORTED_ACTIONS,
    ViewportCallbacks,
    friendly_target_name,
    normalize_action_name,
    normalize_pid,
    normalize_scenario,
    normalize_target,
)
from ai.assistant import AssistantReply, LocalAssistant, PlannedResponse
from ai.command_parser import diagnose_live_question, parse_commands
from ai.knowledge_base import KNOWLEDGE_ENTRIES, KnowledgeEntry, KnowledgeRetriever
from ai.nb_classifier import (
    MultinomialNaiveBayes,
    PredictionResult,
    stratified_split,
    tokenize_features,
)
from ai.ollama_client import (
    LLMGenerationResult,
    LocalLLMClient,
    LocalLLMError,
    LocalLLMStatus,
    LocalLLMTimeoutError,
    LocalLLMUnavailableError,
    SETUP_INSTRUCTIONS,
    discover_local_llm,
    extract_actions_block,
    rank_local_models,
)

__all__ = [
    "ActionExecutor",
    "ActionResult",
    "ActionSpec",
    "AssistantReply",
    "KNOWLEDGE_ENTRIES",
    "KnowledgeEntry",
    "KnowledgeRetriever",
    "LLMGenerationResult",
    "LocalAssistant",
    "LocalLLMClient",
    "LocalLLMError",
    "LocalLLMStatus",
    "LocalLLMTimeoutError",
    "LocalLLMUnavailableError",
    "MultinomialNaiveBayes",
    "PlannedResponse",
    "PredictionResult",
    "SETUP_INSTRUCTIONS",
    "SUPPORTED_ACTIONS",
    "ViewportCallbacks",
    "diagnose_live_question",
    "discover_local_llm",
    "extract_actions_block",
    "friendly_target_name",
    "normalize_action_name",
    "normalize_pid",
    "normalize_scenario",
    "normalize_target",
    "parse_commands",
    "rank_local_models",
    "stratified_split",
    "tokenize_features",
]
