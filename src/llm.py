
import openai
import json
import re
from typing import Any, Generator, Literal, overload

ModelName = Literal[
    "deepseek-chat",
    "deepseek-reasoner",
    "deepseek-v4-flash",
    "deepseek-ai/DeepSeek-V4-Flash",
    "deepseek-v4-pro",
    "qwen3.5-plus",
    "qwen3.5-flash",
    "qwen3.5-122b-a10b",
    "qwen3.5-35b-a3b",
    "Qwen/Qwen3.6-35B-A3B",
    "qwen3.6-flash",
    "qwen3.6-flash-2026-04-16"
]

class LLM:
    '''LLM backend for agents. Load config from json file or dict.'''
    def __init__(self, config: dict, model: ModelName):
        self.base_url = config.get('base_url', '')
        self.api_key = config.get('api_key', '')
        self.model = model
        self.client = openai.OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )
        self.last_usage = None
        self.last_token_cnt = 0

    def tool_call_to_dict(self, tool_call: Any) -> dict[str, Any]:
        '''Convert an SDK tool call object to a plain dictionary.'''
        if isinstance(tool_call, dict):
            function_data = tool_call.get('function') or {}
            return {
                'id': tool_call.get('id'),
                'type': tool_call.get('type', 'function'),
                'index': tool_call.get('index'),
                'function': {
                    'name': function_data.get('name'),
                    'arguments': function_data.get('arguments', ''),
                },
            }

        function = getattr(tool_call, 'function', None)
        return {
            'id': getattr(tool_call, 'id', None),
            'type': getattr(tool_call, 'type', 'function'),
            'index': getattr(tool_call, 'index', None),
            'function': {
                'name': getattr(function, 'name', None),
                'arguments': getattr(function, 'arguments', '') if function else '',
            },
        }

    def normalize_tool_calls(self, tool_calls: list[Any] | None) -> list[dict[str, Any]]:
        '''Convert tool call objects into plain dictionaries.'''
        return [self.tool_call_to_dict(tool_call) for tool_call in (tool_calls or [])]

    def parse_candidate_json(self, content: str) -> list[Any]:
        '''Parse a JSON payload from LLM output, tolerating code fences and extra text.'''
        if not isinstance(content, str) or not content.strip():
            return []

        def _normalize(parsed: Any) -> list[Any]:
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                if isinstance(parsed.get('candidates'), list):
                    return parsed['candidates']
                return [parsed]
            return []

        def _decode_first_json_blob(text: str) -> Any:
            decoder = json.JSONDecoder()
            for idx, char in enumerate(text):
                if char not in {'[', '{'}:
                    continue
                try:
                    obj, _ = decoder.raw_decode(text[idx:])
                    return obj
                except json.JSONDecodeError:
                    continue
            return None

        cleaned = content.strip()
        # Remove markdown code fences in the output while preserving inner JSON text.
        cleaned = re.sub(r'```(?:json)?', '', cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.replace('```', '')

        parsed: Any = None
        for candidate in (content, cleaned):
            try:
                parsed = json.loads(candidate)
                break
            except json.JSONDecodeError:
                parsed = _decode_first_json_blob(candidate)
                if parsed is not None:
                    break

        if parsed is None:
            return []

        return _normalize(parsed)

    def ask_once(self, msgs: list[dict], tools: list[dict] | None = None, **kwargs) -> dict[str, Any]:
        '''Non-stream call. Return assistant role/content/tool_calls.'''
        req: dict[str, Any] = {
            'model': self.model,
            'messages': msgs,
            'stream': False,
        }
        if tools:
            req['tools'] = tools
        resp = self.client.chat.completions.create(**req, **kwargs)
        self.last_usage = getattr(resp, 'usage', None)
        self.last_token_cnt = self.last_usage.total_tokens if self.last_usage else 0
        msg = resp.choices[0].message
        result: dict[str, Any] = {
            "role": msg.role,
            "content": msg.content,
        }
        tool_calls = self.normalize_tool_calls(msg.tool_calls)
        if tool_calls:
            result['tool_calls'] = tool_calls
        return result
        
    def ask_stream(self, msgs: list[dict], tools: list[dict] | None = None, **kwargs) -> Generator[str, None, dict[str, Any]]:
        '''Stream call. Yield token chunks and return assistant role/content/tool_calls.'''
        content_parts = []
        tool_calls: dict[int, Any] = {}
        self.last_usage = None
        self.last_token_cnt = 0
        req: dict[str, Any] = {
            'model': self.model,
            'messages': msgs,
            'stream': True,
            'stream_options': {'include_usage': True},
        }
        if tools:
            req['tools'] = tools
        gen = self.client.chat.completions.create(**req, **kwargs)
        for chunk in gen:
            if chunk.choices:
                delta = chunk.choices[0].delta
                cur_content = delta.content or ''
                cur_tool_calls = delta.tool_calls or []
                if cur_content:
                    content_parts.append(cur_content)
                    yield cur_content
                for tool_call_chunk in cur_tool_calls:
                    call_index = tool_call_chunk.index
                    if tool_call_chunk.function is not None:
                        tool_call_chunk.function.arguments = tool_call_chunk.function.arguments or ""
                    if call_index not in tool_calls:
                        tool_calls[call_index] = tool_call_chunk
                    else:
                        chunk_function = tool_call_chunk.function
                        exist_function = tool_calls[call_index].function
                        if chunk_function and exist_function:
                            exist_function.arguments += chunk_function.arguments or ""
            if chunk.usage:
                self.last_usage = chunk.usage
                self.last_token_cnt = chunk.usage.total_tokens
        ordered_calls = [tool_calls[i] for i in sorted(tool_calls)]
        result: dict[str, Any] = {
            'role': 'assistant',
            'content': ''.join(content_parts),
        }
        normalized_tool_calls = self.normalize_tool_calls(ordered_calls)
        if normalized_tool_calls:
            result['tool_calls'] = normalized_tool_calls
        return result

    @overload
    def ask(self, msgs: list[dict], tools: list[dict] | None = None, *, stream: Literal[False], **kwargs: Any) -> dict[str, Any]:
        ...

    @overload
    def ask(self, msgs: list[dict], tools: list[dict] | None = None, *, stream: Literal[True] = True, **kwargs: Any) -> Generator[str, None, dict[str, Any]]:
        ...

    def ask(self, msgs: list[dict], tools: list[dict] | None = None, *, stream: bool = True, **kwargs) -> dict[str, Any] | Generator[str, None, dict[str, Any]]:
        '''Compatibility wrapper: stream=False -> ask_once, stream=True -> ask_stream.'''
        return self.ask_stream(msgs, tools, **kwargs) if stream else self.ask_once(msgs, tools, **kwargs)
