"""
Resolution planning stage — preserves the original question cleanly and attaches
structured bilingual/academic query analysis without synthetic rewrite artifacts.
"""

from __future__ import annotations

from ..query_normalizer import normalize_query_for_retrieval
from .contracts import ResolutionInput, ResolutionOutput, ResolutionStrategy


async def plan(input_: ResolutionInput) -> ResolutionOutput:
    """Plan single-hop hybrid retrieval preserving original user question intact."""
    policy_meta = (input_.policy_output.metadata or {}) if input_.policy_output else {}
    q_info = policy_meta.get("query_analysis") or normalize_query_for_retrieval(input_.query)

    return ResolutionOutput(
        strategy=ResolutionStrategy.SINGLE_HOP,
        sub_queries=[input_.query],
        reasoning=(
            f"Hybrid retrieval planned (lang={q_info['language_profile']}, "
            f"historical={q_info['historical_intent']}, future={q_info['future_intent']})."
        ),
        metadata={"query_analysis": q_info},
    )
