# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import regex as re

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.tokenizers.mistral import MistralTokenizer
from vllm.utils.async_utils import make_async

from .base import BaseRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams

logger = init_logger(__name__)


def safe_apply_chat_template(
    tokenizer: MistralTokenizer,
    messages: list[ChatCompletionMessageParam],
    **kwargs,
) -> str | list[int]:
    from mistral_common.exceptions import MistralCommonException

    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    # mistral-common uses assert statements to stop processing of input
    # if input does not comply with the expected format.
    # We convert those assertion errors to ValueErrors so they can be
    # properly caught in the preprocessing_input step
    except (AssertionError, MistralCommonException) as e:
        raise ValueError(str(e)) from e

    # External library exceptions can sometimes occur despite the framework's
    # internal exception management capabilities.
    except Exception as e:
        # Log and report any library-related exceptions for further
        # investigation.
        logger.exception(
            "An error occurred in `mistral_common` while applying chat template"
        )
        raise ValueError(str(e)) from e


_VALID_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_INVALID_TOOL_CALL_NAME = "invalid_tool_call"


def _is_invalid_tool_name(name: Any) -> bool:
    return isinstance(name, str) and not _VALID_TOOL_NAME.fullmatch(name)


def _has_invalid_name(tool_call: Any) -> bool:
    function = tool_call.get("function") if isinstance(tool_call, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    return _is_invalid_tool_name(name)


def _replace_invalid_tool_call_names(
    messages: list[ChatCompletionMessageParam],
) -> list[ChatCompletionMessageParam]:
    """Replace the tool names that mistral-common rejects by `invalid_tool_call`.

    Both assistant tool call names and tool result message names are sanitized.
    Messages without an invalid name are returned unchanged.
    """
    replaced: list[ChatCompletionMessageParam] = []
    invalid_count = 0
    for message in messages:
        if not isinstance(message, dict):
            replaced.append(message)
            continue
        updated_message = message
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            replaced_calls = []
            for call in tool_calls:
                if _has_invalid_name(call):
                    invalid_count += 1
                    replaced_calls.append(
                        {
                            **call,
                            "function": {
                                **call["function"],
                                "name": _INVALID_TOOL_CALL_NAME,
                            },
                        }
                    )
                else:
                    replaced_calls.append(call)
            if replaced_calls != tool_calls:
                updated_message = {**updated_message, "tool_calls": replaced_calls}
        if message.get("role") == "tool" and _is_invalid_tool_name(
            message.get("name")
        ):
            invalid_count += 1
            updated_message = {**updated_message, "name": _INVALID_TOOL_CALL_NAME}
        replaced.append(updated_message)
    if invalid_count:
        logger.warning(
            "Replaced %d invalid tool name(s) in the conversation history with %r "
            "so the request can continue.",
            invalid_count,
            _INVALID_TOOL_CALL_NAME,
        )
    return replaced


def _get_chat_template_kwargs(params: ChatParams) -> dict[str, Any]:
    kwargs = params.get_apply_chat_template_kwargs()
    if params.response_format is not None:
        rf = params.response_format.model_dump(
            mode="json", by_alias=True, exclude_none=True
        )
        # mistral-common only accepts JSON objects and JSON schemas.
        if rf["type"] == "json_object" or "schema" in rf.get("json_schema", {}):
            kwargs["response_format"] = rf
    return kwargs


class MistralRenderer(BaseRenderer[MistralTokenizer]):
    def __init__(
        self,
        config: VllmConfig,
        tokenizer: MistralTokenizer | None,
    ) -> None:
        super().__init__(config, tokenizer)

        self._apply_chat_template_async = make_async(
            safe_apply_chat_template, executor=self._executor
        )

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        tokenizer = self.get_tokenizer()
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        prompt_raw = safe_apply_chat_template(
            tokenizer,
            _replace_invalid_tool_call_names(messages),
            **_get_chat_template_kwargs(params),
        )

        prompt = parse_dec_only_prompt(prompt_raw)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        tokenizer = self.get_tokenizer()
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        prompt_raw = await self._apply_chat_template_async(
            tokenizer,
            _replace_invalid_tool_call_names(messages),
            **_get_chat_template_kwargs(params),
        )

        prompt = parse_dec_only_prompt(prompt_raw)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt
