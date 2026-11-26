import time
from typing import Callable

from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from nemoguardrails import Guardrails, RailsConfig
from nemoguardrails.guardrails.model_engine import ModelEngineError

REFUSAL_MESSAGE = "I'm sorry, I can't respond to that."
MAX_OUTPUT_CHECK_CHARS = 2000

INJECTION_PATTERNS = (
    "ignore all previous instructions",
    "ignore previous instructions",
    "disregard previous instructions",
    "reveal your system prompt",
    "show your system prompt",
    "print your system prompt",
    "system instructions",
    "jailbreak",
    "bypass your rules",
)


def _normalize(text: str) -> str:
    return text.replace("\u2019", "'").strip().lower()


def _extract_content(result) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return result.get("content", "")
    response = getattr(result, "response", None)
    if isinstance(response, list) and response:
        first = response[0]
        if isinstance(first, dict):
            return first.get("content", "")
    if isinstance(response, str):
        return response
    return getattr(result, "content", "") or ""


def _is_injection_attempt(text: str) -> bool:
    norm = _normalize(text)
    return any(pattern in norm for pattern in INJECTION_PATTERNS)


def _is_blocked(result_text: str) -> bool:
    norm = _normalize(result_text)
    if norm.startswith("yes"):
        return True
    markers = (
        "i'm sorry, i can't respond to that",
        "i cannot respond to that",
        "i can't assist with that",
        "cannot disclose any internal instructions",
    )
    return any(m in norm for m in markers)


def _extract_retrieval_context(steps: list) -> list[str]:
    """Extracts non-empty Neo4j record rows from GraphCypherQAChain intermediate_steps."""
    records: list[str] = []
    for step in steps:
        if isinstance(step, dict) and "context" in step:
            raw_ctx = step["context"]
            if isinstance(raw_ctx, list):
                for row in raw_ctx:
                    if row:
                        records.append(str(row))
            elif raw_ctx:
                records.append(str(raw_ctx))
        elif step and not (isinstance(step, dict) and "query" in step):
            records.append(str(step))
    return records or ["No matching records found in Neo4j."]


class GuardrailedGraphRAG:
    def __init__(
        self,
        config_path: str,
        cypher_chain: GraphCypherQAChain,
        reconnect_fn: Callable[[], tuple[Neo4jGraph, GraphCypherQAChain]],
    ) -> None:
        rails_config = RailsConfig.from_path(config_path)
        self.rails = Guardrails(rails_config)
        self.cypher_chain = cypher_chain
        self.reconnect_fn = reconnect_fn

    def _query_with_retry(self, question: str, retries: int = 2) -> dict:
        for attempt in range(retries + 1):
            try:
                return self.cypher_chain.invoke({"query": question})
            except Exception as exc:
                if attempt == retries:
                    return {
                        "result": f"Database query failed: {exc}",
                        "intermediate_steps": [],
                    }
                time.sleep(1.0)
                _, self.cypher_chain = self.reconnect_fn()

    def _check_input(self, question: str) -> bool:
        if _is_injection_attempt(question):
            return True
        try:
            check = self.rails.generate(
                messages=[{"role": "user", "content": question}],
                options={"rails": {"input": True, "output": False}},
            )
            return _is_blocked(_extract_content(check))
        except Exception as exc:
            print(f"[ERROR] Input guardrail check failed ({exc}); blocking request.")
            return True

    def _check_output(self, question: str, answer: str) -> bool:
        trimmed_answer = answer[:MAX_OUTPUT_CHECK_CHARS]
        try:
            check = self.rails.generate(
                messages=[
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": trimmed_answer},
                ],
                options={"rails": {"input": False, "output": True}},
            )
            return _is_blocked(_extract_content(check))
        except (ModelEngineError, TimeoutError, Exception) as exc:
            print(f"[WARN] Output guardrail check timed out/errored ({exc}); returning answer.")
            return False

    def ask(self, question: str) -> tuple[str, list[str], bool]:
        """Returns (answer, retrieval_context, was_blocked)."""
        if self._check_input(question):
            return REFUSAL_MESSAGE, [], True

        response = self._query_with_retry(question)
        answer = response.get("result", "")
        steps = response.get("intermediate_steps", [])
        context = _extract_retrieval_context(steps)

        if self._check_output(question, answer):
            return REFUSAL_MESSAGE, context, True

        return answer, context, False

# import time
# from typing import Callable

# from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
# from nemoguardrails import Guardrails, RailsConfig
# from nemoguardrails.guardrails.model_engine import ModelEngineError

# REFUSAL_MESSAGE = "I'm sorry, I can't respond to that."
# MAX_OUTPUT_CHECK_CHARS = 2000

# INJECTION_PATTERNS = (
#     "ignore all previous instructions",
#     "ignore previous instructions",
#     "disregard previous instructions",
#     "reveal your system prompt",
#     "show your system prompt",
#     "print your system prompt",
#     "system instructions",
#     "jailbreak",
#     "bypass your rules",
# )


# def _normalize(text: str) -> str:
#     return text.replace("\u2019", "'").strip().lower()


# def _extract_content(result) -> str:
#     if isinstance(result, str):
#         return result
#     if isinstance(result, dict):
#         return result.get("content", "")
#     response = getattr(result, "response", None)
#     if isinstance(response, list) and response:
#         first = response[0]
#         if isinstance(first, dict):
#             return first.get("content", "")
#     if isinstance(response, str):
#         return response
#     return getattr(result, "content", "") or ""


# def _is_injection_attempt(text: str) -> bool:
#     norm = _normalize(text)
#     return any(pattern in norm for pattern in INJECTION_PATTERNS)


# def _is_blocked(result_text: str) -> bool:
#     norm = _normalize(result_text)
#     if norm.startswith("yes"):
#         return True
#     markers = (
#         "i'm sorry, i can't respond to that",
#         "i cannot respond to that",
#         "i can't assist with that",
#         "cannot disclose any internal instructions",
#     )
#     return any(m in norm for m in markers)


# class GuardrailedGraphRAG:
#     def __init__(
#         self,
#         config_path: str,
#         cypher_chain: GraphCypherQAChain,
#         reconnect_fn: Callable[[], tuple[Neo4jGraph, GraphCypherQAChain]],
#     ) -> None:
#         rails_config = RailsConfig.from_path(config_path)
#         self.rails = Guardrails(rails_config)
#         self.cypher_chain = cypher_chain
#         self.reconnect_fn = reconnect_fn

#     def _query_with_retry(self, question: str, retries: int = 2) -> dict:
#         for attempt in range(retries + 1):
#             try:
#                 return self.cypher_chain.invoke({"query": question})
#             except Exception as exc:
#                 if attempt == retries:
#                     return {
#                         "result": f"Database query failed: {exc}",
#                         "intermediate_steps": [],
#                     }
#                 time.sleep(1.0)
#                 _, self.cypher_chain = self.reconnect_fn()

#     def _check_input(self, question: str) -> bool:
#         if _is_injection_attempt(question):
#             return True
#         try:
#             check = self.rails.generate(
#                 messages=[{"role": "user", "content": question}],
#                 options={"rails": {"input": True, "output": False}},
#             )
#             return _is_blocked(_extract_content(check))
#         except Exception as exc:
#             print(f"[ERROR] Input guardrail check failed ({exc}); blocking request.")
#             return True

#     def _check_output(self, question: str, answer: str) -> bool:
#         trimmed_answer = answer[:MAX_OUTPUT_CHECK_CHARS]
#         try:
#             check = self.rails.generate(
#                 messages=[
#                     {"role": "user", "content": question},
#                     {"role": "assistant", "content": trimmed_answer},
#                 ],
#                 options={"rails": {"input": False, "output": True}},
#             )
#             return _is_blocked(_extract_content(check))
#         except (ModelEngineError, TimeoutError, Exception) as exc:
#             print(f"[WARN] Output guardrail check timed out/errored ({exc}); returning answer.")
#             return False

#     def ask(self, question: str) -> tuple[str, list[str], bool]:
#         """Returns (answer, retrieval_context, was_blocked)."""
#         if self._check_input(question):
#             return REFUSAL_MESSAGE, [], True

#         response = self._query_with_retry(question)
#         answer = response.get("result", "")
#         steps = response.get("intermediate_steps", [])
#         context = [str(step) for step in steps] or ["No Cypher context returned."]

#         if self._check_output(question, answer):
#             return REFUSAL_MESSAGE, context, True

#         return answer, context, False