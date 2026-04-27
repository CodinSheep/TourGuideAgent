from .llm import LLM
from .logger import logger
from typing import Generator, Optional, Literal
import json
import re
from datetime import datetime
from .divination import LiuYaoUtils
from .navigation import NavigationUtils
from .work_mem import WorkMemory

from .config import *
        
class BaseHandler():
    '''Base handler with some dummy tools.'''
    def __init__(self, llm: LLM):
        self.llm = llm
        self.location_candidates: Optional[list[str]] = None
        self.deity_candidates: Optional[list[str]] = None
    
    def extract_json_object(self, text: str) -> dict:
        '''Best-effort extract a JSON object from model output.'''
        if not text:
            return {}
        cleaned = text.strip()
        if cleaned.startswith('```'):
            cleaned = re.sub(r'^```[a-zA-Z]*\n?', '', cleaned)
            cleaned = re.sub(r'\n?```$', '', cleaned)
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            pass

        match = re.search(r'\{[\s\S]*\}', cleaned)
        if not match:
            return {}
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}

    def get_location_candidates(self) -> list[str]:
        if self.location_candidates is None:
            self.location_candidates = NavigationUtils.get_location_list()
        return self.location_candidates

    def get_deity_candidates(self) -> list[str]:
        if self.deity_candidates is None:
            deity_list = NavigationUtils.get_deity_list()
            if deity_list and deity_list[0].get('query_error'):
                self.deity_candidates = []
            else:
                self.deity_candidates = [item.get('name', '') for item in deity_list if item.get('name')]
        return self.deity_candidates

    def align_entity(self, entity_type: str, query: str) -> str:
        '''Align user entity mention to a canonical location/deity name via LLM.'''
        if not query or not isinstance(query, str):
            return query

        if entity_type == 'location':
            candidates = self.get_location_candidates()
        elif entity_type == 'deity':
            candidates = self.get_deity_candidates()
        else:
            return query

        if not candidates:
            return query
        if query in candidates:
            return query

        payload = {
            'entity_type': entity_type,
            'query': query,
            'candidates': candidates
        }
        try:
            align_res = self.llm.ask([
                {'role': 'system', 'content': NavigationUtils.alignment_prompt},
                {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}
            ], stream=False)
            parsed = self.extract_json_object(align_res.get('content', ''))
        except Exception as exc:
            logger.warning('Entity alignment failed (%s): %s', entity_type, exc)
            return query

        aligned_name = (parsed.get('aligned_name') or '').strip()
        if aligned_name and aligned_name in candidates:
            logger.info('Entity aligned: [%s] %s -> %s', entity_type, query, aligned_name)
            return aligned_name
        return query

class ToolHandler(BaseHandler):
    '''Extract, Execute tools. Return the results.'''
    def __init__(self, llm: LLM, tool_schema: list[dict]):
        super().__init__(llm)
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
            logger.info(f'\nTool Calling 🔄 {name}\n  params: {params_str}\n')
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
        start_aligned = self.align_entity('location', start)
        end_aligned = self.align_entity('location', end)
        path = NavigationUtils.search_path(start_aligned, end_aligned)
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
        aligned_name = self.align_entity('location', location_name)
        info = NavigationUtils.get_location_info(aligned_name)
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
        aligned_name = self.align_entity('deity', deity_name)

        brief_desc = ''
        deity_info = NavigationUtils.get_deity_info([aligned_name])
        if deity_info and isinstance(deity_info, list) and isinstance(deity_info[0], dict):
            brief_desc = str(deity_info[0].get('description') or '').strip()

        deity_dir = MEM_DIR / 'fact' / 'deity'
        # Prefer exact filename, then numbered filename like 01_xxx.md.
        candidates = [deity_dir / f'{aligned_name}.md']
        candidates.extend(sorted(deity_dir.glob(f'*_{aligned_name}.md')))
        if not candidates or not any(path.exists() for path in candidates):
            # Fallback: tolerate partial matches in case of naming variants.
            candidates = sorted(deity_dir.glob(f'*{aligned_name}*.md'))

        doc_text = ''
        for path in candidates:
            if path.exists():
                doc_text = path.read_text(encoding='utf-8')
                break

        if doc_text:
            doc_text = re.sub(r'^\s*#\s+.*(?:\r?\n)+', '', doc_text.lstrip(), count=1)

        if not brief_desc and not doc_text:
            return f'未找到神祇资料：{aligned_name}'

        parts = [f'## {aligned_name}', '']
        parts.append('### 简要描述')
        parts.append(brief_desc if brief_desc else '暂无数据库描述。')
        parts.append('')
        parts.append('### 详细介绍')
        parts.append(doc_text if doc_text else '暂无对应文档内容。')
        return '\n'.join(parts)

    def undefined_tool(self, **kwargs) -> str:
        '''Fallback for undefined tools.'''
        return '工具未定义。'

class ToolAgent():
    ''''An agent that can use tools.'''
    def __init__(self, llm: LLM, system_prompt: str, sop_list: str, handler: ToolHandler, work_mem: WorkMemory, max_turns = 100, max_retries = 2):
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
            self.work_mem.auto_compact()
            logger.info(f'=== Turn {self.cur_turn} ===')
            cur_input = self.get_user_input()
            if cur_input == '/exit':
                break
            elif cur_input == '/memory':
                logger.debug('\n== Current Work Memory ==\n%s', self.work_mem.readable_format(self.work_mem.raw_msg))
                continue
            retrieved_info = self.work_mem.auto_retrieve(cur_input)
            cur_input += '\n\n' + retrieved_info
            self.work_mem.add({'role': 'user', 'content': cur_input})
            self.work_mem.auto_dream()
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
                        self.work_mem.add(tool_res)
                else:
                    self.state = 'done'
            self.cur_turn += 1
        if self.state == 'error':
            logger.error('Agent stopped due to error.')
            
    def chat(self) -> Generator[str, None, dict | None]:
        '''Multi-turn chat given a user input.'''
        turn_tokens = 0
        gen: dict | None = None
        for attempt in range(self.max_retries + 1):
            gen = yield from self.llm.ask(self.work_mem.raw_msg, self.valid_tools)
            used_tokens = int(self.llm.last_token_cnt or 0)
            turn_tokens = used_tokens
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
        self.work_mem.cur_context_length = turn_tokens if turn_tokens > 0 else self.work_mem.cur_context_length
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
    
    system_prompt_path = ASSETS_DIR / 'system_prompt.md'
    with open(system_prompt_path, 'r', encoding='utf-8') as f:
        system_prompt = f.read()
    layout_path = MEM_DIR / 'fact' / 'layout.md'
    with open(layout_path, 'r', encoding='utf-8') as f:
        layout = f.read()
        system_prompt += '\n\n' + layout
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
    agent_loop_llm = LLM(LLM_CONFIG['deepseek'], model='deepseek-chat')
    agent = ToolAgent(agent_loop_llm, system_prompt, sop_list, handler, work_mem, max_turns=100)
    agent.run()
    
if __name__ == "__main__":
    main()