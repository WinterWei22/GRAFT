"""Bottom-up sliding-window reranking with retrieval-order confidence fallback."""
from __future__ import annotations

import json

from graft.grpo.records import build_prompt
from graft.grpo.reward import extract_candidate_index


def rerank(record, generate, *, window_size=5, passes=2, confidence_fallback=True):
    """Rerank a retrieval-ordered list; ``generate`` accepts chat messages.

    Windows advance from the end to the front, stride one, over the current
    ranking. Each window is presented in original retrieval order. Returned
    indices refer to the original candidate list, never to a window position.
    """
    if window_size < 2 or passes < 1:
        raise ValueError("window_size >= 2 and passes >= 1 are required")
    candidates = record["candidates"]
    if not candidates:
        raise ValueError("No candidates")
    ranking = list(range(len(candidates)))
    trace = []
    width = min(window_size, len(ranking))
    if len(ranking) == 1:
        build_prompt(record)
        return {"candidate_index": 1, "ranking": [1], "trace": trace}
    for pass_id in range(passes):
        for start in range(len(ranking) - width, -1, -1):
            window = sorted(ranking[start:start + width])
            prompt = build_prompt(dict(record, candidates=[candidates[i] for i in window]))
            response = generate(prompt)
            index = extract_candidate_index(response)
            try:
                answer = json.loads(response)
                confidence = answer.get("confidence") if isinstance(answer, dict) else None
            except (ValueError, TypeError):
                confidence = None
            fallback = index is None or not 1 <= index <= width
            fallback |= confidence_fallback and confidence not in ("high", "medium")
            selected = window[0] if fallback else window[index - 1]
            segment = ranking[start:start + width]
            segment.remove(selected)
            ranking[start:start + width] = [selected] + segment
            trace.append({"pass": pass_id + 1, "start": start,
                          "window": [i + 1 for i in window], "response": response,
                          "confidence": confidence, "fallback": bool(fallback),
                          "selected": selected + 1})
    return {"candidate_index": ranking[0] + 1, "ranking": [i + 1 for i in ranking], "trace": trace}
