"""Frozen DFM16 conversation normalization and Jinja rendering."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import jinja2
from tokenizers import Tokenizer


@dataclass
class Example:
    prompt_messages: list[dict[str, Any]]
    assistant_message: dict[str, Any]
    tools: list[dict[str, Any]]
    condition: str
    instruction: str
    response: str


def first_string(row: dict[str, Any], fields: tuple[str, ...]) -> str | None:
    for field in fields:
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def parse_json_maybe(value: Any) -> Any:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def normalize_tool_calls(value: Any) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    if isinstance(value, list):
        return value
    parsed = parse_json_maybe(value)
    if isinstance(parsed, list):
        return parsed
    if not isinstance(value, str) or not value.strip():
        return None
    calls: list[dict[str, Any]] = []
    for idx, line in enumerate(x.strip() for x in value.splitlines() if x.strip()):
        if "(" not in line or not line.endswith(")"):
            return None
        name, args = line.split("(", 1)
        calls.append(
            {
                "type": "function",
                "id": f"call_{idx}",
                "function": {"name": name.strip(), "arguments": args[:-1]},
            }
        )
    return calls or None


def normalize_tool_call_arguments(
    tool_calls: list[dict[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    if not tool_calls:
        return tool_calls
    normalized: list[dict[str, Any]] = []
    for call in tool_calls:
        call = dict(call)
        function = call.get("function")
        if isinstance(function, dict):
            function = dict(function)
            arguments = function.get("arguments")
            parsed = parse_json_maybe(arguments)
            if isinstance(parsed, dict):
                function["arguments"] = parsed
            call["function"] = function
        elif isinstance(function, str) and function.strip():
            arguments = call.get("arguments", call.get("parameters", {}))
            parsed = parse_json_maybe(arguments)
            if isinstance(parsed, dict):
                arguments = parsed
            call["function"] = {"name": function.strip(), "arguments": arguments}
            call.setdefault("type", "function")
        normalized.append(call)
    return normalized


def normalize_message(message: dict[str, Any]) -> dict[str, Any]:
    raw_role = message.get("role")
    role = str(raw_role or ("system" if message.get("functions") else "user"))
    if role == "environment":
        role = "tool"
    content = message.get("content", "")
    if content is None:
        content = ""
    out: dict[str, Any] = {"role": role, "content": content}
    for key in (
        "reasoning",
        "reasoning_content",
        "tool_responses",
        "tool_call_id",
        "name",
    ):
        if key in message:
            out[key] = message[key]
    if role == "tool":
        if not out.get("name"):
            out["name"] = "tool"
        if not out.get("tool_call_id"):
            out["tool_call_id"] = "call_0"
    if "tool_calls" in message:
        out["tool_calls"] = normalize_tool_call_arguments(
            normalize_tool_calls(message["tool_calls"])
        )
    elif "function_calls" in message:
        out["tool_calls"] = normalize_tool_call_arguments(
            normalize_tool_calls(message["function_calls"])
        )
    return out


def tools_from_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for message in messages:
        tools = message.get("functions")
        parsed = parse_json_maybe(tools)
        if isinstance(parsed, list):
            return parsed
    return []


def examples_from_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    target_message_index: int | None = None,
) -> Iterable[Example]:
    history: list[dict[str, Any]] = []
    example_tools = tools if tools is not None else tools_from_messages(messages)
    if target_message_index is not None and not 0 <= target_message_index < len(
        messages
    ):
        raise ValueError(
            f"target_message_index={target_message_index} is outside {len(messages)} messages"
        )
    for message_index, raw in enumerate(messages):
        message = normalize_message(raw)
        role = str(message.get("role", "")).lower()
        content = message.get("content", "")
        has_tool_calls = bool(message.get("tool_calls"))
        selected = target_message_index is None or message_index == target_message_index
        if (
            selected
            and role == "assistant"
            and ((isinstance(content, str) and content.strip()) or has_tool_calls)
        ):
            yield Example(
                prompt_messages=[dict(m) for m in history],
                assistant_message=message,
                tools=example_tools,
                condition="direct",
                instruction=json.dumps(history, ensure_ascii=False),
                response=content if isinstance(content, str) else "",
            )
        history.append(message)


def render(
    template: jinja2.Template,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str:
    return template.render(
        messages=messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
        bos_token="<bos>",
        eos_token="<eos>",
    )


def tokenize_example(
    tokenizer: Tokenizer,
    template: jinja2.Template,
    example: Example,
    enable_thinking: bool,
    max_seq_len: int | None = None,
    preserve_first_user: bool = False,
) -> tuple[list[int], list[int]] | None:
    def encode(
        prompt_messages: list[dict[str, Any]],
    ) -> tuple[list[int], list[int]] | None:
        if not prompt_messages:
            return None
        prompt_text = render(
            template, prompt_messages, example.tools, True, enable_thinking
        )
        full_text = render(
            template,
            prompt_messages + [example.assistant_message],
            example.tools,
            False,
            enable_thinking,
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False).ids
        full_ids = tokenizer.encode(full_text, add_special_tokens=False).ids
        if full_ids[: len(prompt_ids)] != prompt_ids:
            return None
        response_ids = full_ids[len(prompt_ids) :]
        if not prompt_ids or len(response_ids) < 2:
            return None
        return prompt_ids, response_ids

    encoded = encode(example.prompt_messages)
    if encoded is None or max_seq_len is None or sum(map(len, encoded)) <= max_seq_len:
        return encoded

    # Preserve native roles and the newest causal context. A leading system
    # message is pinned; older turns are removed only at complete user-message
    # boundaries. Never truncate the target assistant response.
    history = example.prompt_messages
    pinned_system = (
        history[:1] if history[0].get("role") in {"system", "developer"} else []
    )
    first_user = next(
        (
            index
            for index, message in enumerate(history)
            if message.get("role") == "user"
        ),
        None,
    )
    starts = [
        index
        for index in range(1 if pinned_system else 0, len(history))
        if history[index].get("role") == "user"
    ]
    best: tuple[list[int], list[int]] | None = None
    low, high = 0, len(starts) - 1
    while low <= high:
        middle = (low + high) // 2
        start = starts[middle]
        anchor = (
            [history[first_user]]
            if preserve_first_user and first_user is not None and start != first_user
            else []
        )
        candidate = pinned_system + anchor + history[start:]
        candidate_encoded = encode(candidate)
        if (
            candidate_encoded is not None
            and sum(map(len, candidate_encoded)) <= max_seq_len
        ):
            best = candidate_encoded
            high = middle - 1
        else:
            low = middle + 1
    if best is not None:
        return best

    # Agent trajectories often contain one user request followed by many
    # assistant-call/tool-result pairs. Preserve that request and trim only
    # complete older call/result groups, beginning the retained suffix at an
    # assistant call whose predecessor was a tool result.
    user_indices = [
        index for index, message in enumerate(history) if message.get("role") == "user"
    ]
    if not user_indices or not any(
        message.get("role") == "tool" for message in history
    ):
        return None
    latest_user = user_indices[-1]
    tool_cycle_starts = [
        index
        for index in range(latest_user + 1, len(history))
        if history[index].get("role") == "assistant"
        and history[index - 1].get("role") == "tool"
    ]
    low, high = 0, len(tool_cycle_starts) - 1
    while low <= high:
        middle = (low + high) // 2
        candidate = (
            pinned_system
            + [history[latest_user]]
            + history[tool_cycle_starts[middle] :]
        )
        candidate_encoded = encode(candidate)
        if (
            candidate_encoded is not None
            and sum(map(len, candidate_encoded)) <= max_seq_len
        ):
            best = candidate_encoded
            high = middle - 1
        else:
            low = middle + 1
    return best
