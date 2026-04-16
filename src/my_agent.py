from .llm import LLM
from .logger import logger
from typing import Generator, Optional, Literal
import json
import re
from pathlib import Path
from .divination import LiuYaoUtils
from .navigation import NavigationUtils

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / 'assets'
MEM_DIR = PROJECT_ROOT / 'mem'
LLM_CONFIG = {
    "model_name": {
        "base_url": "http://example.com/api",
        "api_key": "your_api_key_here"
    }
}

class WorkMemory():
    ''' A simple message list '''
    def __init__(self, llm: LLM):
        self.raw_msg : list[dict] = []
        self.llm = llm
        
    def add(self, msg: dict):
        self.raw_msg.append(msg)
        
    def readable_format(self, num: int = 0) -> str:
        '''Format work memory into a human-readable multi-line string. num specifies how many recent messages to include. if num=0, include all.'''
        lines = []
        if num > 0:
            msg_list = self.raw_msg[-num:]
            start = len(self.raw_msg) - num
        else:
            msg_list = self.raw_msg
            start = 0
        for idx, msg in enumerate(msg_list, start):
            role = msg.get('role', 'unknown')
            content = msg.get('content', '')
            lines.append(f'[{idx}] role: {role}')
            for key, value in msg.items():
                if key in {'role', 'content'}:
                    continue
                lines.append(f'    {key}: {value}')
            lines.append('    content:')
            if isinstance(content, str) and content:
                for content_line in content.splitlines():
                    lines.append(f'      {content_line}')
            elif content:
                lines.append(f'      {content}')
            else:
                lines.append('      <empty>')
            lines.append('')
        return '\n'.join(lines).rstrip()
    
    def auto_dream(self):
        ''' User llm to '''
           
class ToolHandler():
    '''Extract, Execute tools. Return the results.'''
    def __init__(self, llm: LLM, tool_schema: list[dict]):
        self.llm = llm
        self.tool_map = {}
        for tool in tool_schema:
            name = tool['function']['name']
            self.tool_map[name] = getattr(self, name) if hasattr(self, name) else self.undefined_tool
        self.tool_schema = tool_schema
    
    def execute_tool(self, tool_calls: list) -> list:
        '''Execute the tool call list and return the result list.'''
        res = []
        for call in tool_calls:
            if isinstance(call, dict):
                function_data = call.get('function') or {}
                name = function_data.get('name')
                arguments = function_data.get('arguments', '{}')
                call_id = call.get('id')
            else:
                name = call.function.name
                arguments = call.function.arguments
                call_id = call.id
            try:
                params = json.loads(arguments)
            except json.JSONDecodeError:
                res.append({
                    'role': 'tool',
                    'content': f'工具参数不是合法JSON: {arguments}',
                    'tool_call_id': call_id
                })
                continue
            params_str = json.dumps(params, ensure_ascii=False)
            print(f'\n> Tool Calling 🔄 {name}\n  params: {params_str}\n')
            result = self.tool_map[name](**params) if name in self.tool_map else self.undefined_tool()
            res.append({
                'role': 'tool',
                'content': result,
                'tool_call_id': call_id
            })
        return res

    def read_sop(self, sop_id: int) -> str:
        '''Read SOP from ./mem/sop/{sop_id}.md and return raw markdown section text.'''
        sop_path = MEM_DIR / 'sop' / f'{sop_id}.md'
        if not sop_path.exists():
            return f'SOP文件不存在: {sop_path}'
        with open(sop_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return content

    def search_map(self, start: str, end: str) -> str:
        '''A dummy tool to search the map.'''
        path = NavigationUtils.search_path(start, end)
        res = self.llm.ask([
            {'role': 'system', 'content': NavigationUtils.space_prompt},
            {'role': 'user', 'content': json.dumps(path, ensure_ascii=False)}
        ], stream=False)
        return res['content']

    def get_map(self) -> str:
        '''A dummy tool to get all locations.'''
        loc_list = NavigationUtils.get_location_list()
        return json.dumps(loc_list, ensure_ascii=False)
    
    def get_location_detail(self, location_name: str) -> str:
        '''A dummy tool to get detailed location info.'''
        info = NavigationUtils.get_location_info(location_name)
        res = self.llm.ask([
            {'role': 'system', 'content': NavigationUtils.space_prompt},
            {'role': 'user', 'content': json.dumps(info, ensure_ascii=False)}
        ], stream=False)
        return res['content']

    def play_divination(self, sex: str, question: str) -> str:
        '''A dummy tool to get & analyze divination.'''
        divination = LiuYaoUtils.assemble_divination(sex, question)
        LiuYaoUtils.display_divination(divination)
        res = self.llm.ask([
            {'role': 'system', 'content': LiuYaoUtils.prompt},
            {'role': 'user', 'content': json.dumps(divination, ensure_ascii=False)}
        ], stream=False)
        return res['content']

    def get_proper_deity(self, user_query: str, top_k: int = 3) -> str:
        '''A dummy tool to get proper deity based on user query. TOP_K specifies how many candidates to return.'''
        deity_list = NavigationUtils.get_deity_list()
        if deity_list[0].get('query_error'):
            return json.dumps(deity_list, ensure_ascii=False)
        res = self.llm.ask([
            {'role': 'system', 'content': NavigationUtils.deity_prompt},
            {'role': 'user', 'content': json.dumps({ "user_query": user_query, "deity_list": deity_list }, ensure_ascii=False)}
        ], stream=False)
        candidates = json.loads(res['content'])[:top_k]
        res = NavigationUtils.get_deity_info(candidates)
        return json.dumps(res, ensure_ascii=False)

    def get_deity_detail(self, deity_name: str) -> str:
        '''A dummy tool to get detailed deity info.'''
        info = NavigationUtils.get_deity_info([deity_name])
        if info and isinstance(info, list):
            info = info[0]
        else: info = {"error": "神祇信息未找到"}
        return json.dumps(info, ensure_ascii=False)

    def undefined_tool(self, **kwargs) -> str:
        '''Fallback for undefined tools.'''
        return '工具未定义。'

class ToolAgent():
    ''''An agent that can use tools.'''
    def __init__(self, llm: LLM, system_prompt: str, sop_list: str, handler: ToolHandler, work_mem: WorkMemory, max_turns = 10, max_retries = 2):
        self.llm = llm
        self.work_mem = work_mem
        self.tokens = 0
        self.cur_turn = 0
        self.system_prompt = system_prompt
        self.sop_list = sop_list
        self.handler = handler
        self.max_turns = max_turns
        self.max_retries = max_retries
        self.valid_tools = []
        self.state: Literal['executing', 'done', 'error'] = 'done'
        
    def run(self):
        '''Run the agent loop.'''
        self.work_mem.add({'role': 'system', 'content': self.assemble_sys_prompt()})
        while(self.cur_turn < self.max_turns and self.state != 'error'):
            logger.info(f'=== Turn {self.cur_turn} ===')
            cur_input = self.get_user_input()
            if cur_input == 'exit':
                break
            self.work_mem.add({'role': 'user', 'content': cur_input})
            self.state = 'executing'
            self.update_valid_tools()
            while self.state != 'done':
                gen = self.chat()
                res = None
                while True:
                    try:
                        chunk = next(gen)
                        print(chunk, end='', flush=True)
                    except StopIteration as e:
                        res = e.value
                        break
                if not isinstance(res, dict):
                    logger.warning('LLM did not return a valid assistant message dict.')
                    self.state = 'error'
                    break
                self.work_mem.add(res)
                tool_calls = res.get('tool_calls') or []
                if tool_calls:
                    tool_results = self.handler.execute_tool(tool_calls)
                    for tool_res in tool_results:
                        # print(f"\n> Tool Result 🛠️\n{tool_res['content']}\n")
                        self.work_mem.add(tool_res)
                else:
                    self.state = 'done'
            self.cur_turn += 1
        if self.state == 'error':
            logger.error('Agent stopped due to error.')            
        logger.debug('[RAW Mem Start]\n%s\n[RAW Mem End]', self.work_mem.readable_format())
            
    def chat(self) -> Generator[str, None, dict | None]:
        '''Multi-turn chat given a user input.'''
        turn_tokens = 0
        gen: dict | None = None
        for attempt in range(self.max_retries + 1):
            gen = yield from self.llm.ask(self.work_mem.raw_msg, self.valid_tools)
            used_tokens = int(self.llm.last_token_cnt or 0)
            turn_tokens += used_tokens
            self.tokens += used_tokens
            if isinstance(gen, dict):
                break
            if attempt < self.max_retries:
                retry_no = attempt + 1
                msg = f'LLM returned empty content. Retrying ({retry_no}/{self.max_retries})...'
                logger.warning(msg)
        print("\n")
        token_msg = f'Token usage - this turn: {turn_tokens}, total: {self.tokens}'
        logger.info(token_msg)
        return gen
            
    def get_user_input(self) -> str:
        '''Get user input through any interface'''
        user_input = input('>')
        # return '\n<user_input>\n' + user_input + '\n</user_input>\n'
        return user_input
    
    def update_valid_tools(self):
        '''Dynamically adjust tools for the current turn based on input & context.'''
        # TODO: implement a more intelligent tool selection mechanism based on the current work memory and user input. For now, we just return all tools.
        self.valid_tools = self.handler.tool_schema
        
    def assemble_sys_prompt(self) -> str:
        '''Assemble the system prompt with SOP list and tool schema.'''
        return self.system_prompt + '\n\n' + self.sop_list
    
def main():
    llm_config_path = ASSETS_DIR / 'llm_config.json'
    with open(llm_config_path, 'r', encoding='utf-8') as f:
        LLM_CONFIG = json.load(f)
    system_prompt_path = ASSETS_DIR / 'system_prompt.md'
    with open(system_prompt_path, 'r', encoding='utf-8') as f:
        system_prompt = f.read()
    sop_list_path = MEM_DIR / 'sop_list.md'
    with open(sop_list_path, 'r', encoding='utf-8') as f:
        sop_list = f.read()
    tool_schema_path = MEM_DIR / 'tool_schema.json'
    with open(tool_schema_path, 'r', encoding='utf-8') as f:
        tool_schema = json.load(f)
    handler_llm = LLM(LLM_CONFIG['deepseek'], model='deepseek-chat')
    handler = ToolHandler(handler_llm, tool_schema)
    work_mem_llm = LLM(LLM_CONFIG['deepseek'], model='deepseek-chat')
    work_mem = WorkMemory(work_mem_llm)
    agent_loop_llm = LLM(LLM_CONFIG['qwen'], model='qwen3.5-plus')
    agent = ToolAgent(agent_loop_llm, system_prompt, sop_list, handler, work_mem, max_turns=100)
    agent.run()
    
if __name__ == "__main__":
    main()