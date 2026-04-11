
import openai
import json
from typing import Generator, Literal, overload

class llm():
    '''LLM backend for agents. Load config from json file or dict.'''
    def __init__(self, config):
        if isinstance(config, str):
            json_path = config
            with open(json_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
        
        self.base_url = config.get('base_url', '')
        self.api_key = config.get('api_key', '')
        self.model = config.get('model', '')
        self.client = openai.OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )
        self.last_usage = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
        }
        self.last_usage_tokens = 0

    def ask_once(self, msgs: list) -> str:
        '''Non-stream call. Return the full response text once.'''
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=msgs,
            stream=False,
        )
        usage = getattr(resp, 'usage', None)
        if usage:
            self.last_usage = {
                'prompt_tokens': usage.prompt_tokens,
                'completion_tokens': usage.completion_tokens,
                'total_tokens': usage.total_tokens,
            }
            self.last_usage_tokens = usage.total_tokens or 0
        else:
            self.last_usage = {
                'prompt_tokens': 0,
                'completion_tokens': 0,
                'total_tokens': 0,
            }
            self.last_usage_tokens = 0
        return resp.choices[0].message.content or ''

    def ask_stream(self, msgs: list) -> Generator[str, None, str]:
        '''Stream call. Yield token chunks and return full response text.'''
        content_parts = []
        self.last_usage = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
        }
        self.last_usage_tokens = 0
        gen = self.client.chat.completions.create(
            model=self.model,
            messages=msgs,
            stream=True,
            stream_options={"include_usage": True},
        )
        for chunk in gen:
            if chunk.choices:
                cur = chunk.choices[0].delta.content or ''
                if cur:
                    content_parts.append(cur)
                    yield cur
            elif chunk.usage:
                self.last_usage = {
                    'prompt_tokens': chunk.usage.prompt_tokens,
                    'completion_tokens': chunk.usage.completion_tokens,
                    'total_tokens': chunk.usage.total_tokens,
                }
                self.last_usage_tokens = chunk.usage.total_tokens or 0
        return ''.join(content_parts)

    @overload
    def ask(self, msgs: list, stream: Literal[False]) -> str:
        ...

    @overload
    def ask(self, msgs: list, stream: Literal[True] = True) -> Generator[str, None, str]:
        ...

    def ask(self, msgs: list, stream=True) -> str | Generator[str, None, str]:
        '''Compatibility wrapper: stream=False -> ask_once, stream=True -> ask_stream.'''
        return self.ask_stream(msgs) if stream else self.ask_once(msgs)
