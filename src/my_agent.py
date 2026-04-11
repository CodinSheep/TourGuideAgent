from .llm import llm
from .logger import logger
from typing import Generator, Optional, Dict
import json
import re
from pathlib import Path
from .divination import LiuYaoUtils
from .navigation import NavigationUtils

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / 'assets'
MEM_DIR = PROJECT_ROOT / 'mem'

class SOPLoader:
    '''Load and parse SOP files, supporting step-by-step reading'''
    
    def __init__(self, sop_path: Path):
        '''Initialize SOPLoader with a SOP file path'''
        with open(sop_path, 'r', encoding='utf-8') as f:
            self.content = f.read()
        self.steps = self.parse_steps()
        self.name = self.extract_name()
    
    def extract_name(self) -> str:
        '''Extract the title from the first line (# ...)'''
        lines = self.content.split('\n')
        for line in lines:
            if line.startswith('# '):
                return line[2:].strip()
        return "未命名SOP"
    
    def parse_steps(self) -> list[Dict]:
        '''Parse SOP content into steps. Each step starts with "## N."'''
        steps = []
        lines = self.content.split('\n')
        current_step = None
        current_content = []
        
        for line in lines:
            # Match "## N." where N is a number
            match = re.match(r'^##\s+(\d+)\.\s*(.*)$', line)
            if match:
                # Save previous step
                if current_step is not None:
                    steps.append({
                        'number': current_step,
                        'content': '\n'.join(current_content).strip()
                    })
                # Start new step
                current_step = int(match.group(1))
                current_content = [match.group(2)] if match.group(2) else []
            else:
                # Add line to current step
                if current_step is not None:
                    current_content.append(line)
        
        # Save last step
        if current_step is not None:
            steps.append({
                'number': current_step,
                'content': '\n'.join(current_content).strip()
            })
        
        return steps
    
    def get_total_steps(self) -> int:
        '''Get total number of steps'''
        return len(self.steps)
    
    def get_step(self, step_num: int) -> Optional[str]:
        '''Get content of a specific step with progress info'''
        for step in self.steps:
            if step['number'] == step_num:
                remaining = self.get_total_steps() - step_num
                hint = '' if remaining > 0 else "（最后一步）"
                return f"# {self.name}\n\n" + f"## 第{step_num}步 {hint} \n\n {step['content']}"
        return None

class WorkMemory():
    ''' A simple message list '''
    def __init__(self):
        self.raw_msg : list[dict] = []
    
    def add(self, msg: dict):
        self.raw_msg.append(msg)
        
    def readable_format(self, num = 2) -> str:
        '''Format work memory into a human-readable multi-line string. num specifies how many recent messages to include.'''
        lines = []
        msg_list = self.raw_msg
        for idx, msg in enumerate(msg_list[-num:], start=len(msg_list)-num):
            role = msg.get('role', 'unknown')
            content = msg.get('content', '')
            lines.append(f'[{idx}] role: {role}')
            lines.append('    content:')
            if content:
                for content_line in content.splitlines():
                    lines.append(f'      {content_line}')
            else:
                lines.append('      <empty>')
            lines.append('')
        return '\n'.join(lines).rstrip()
    
    def auto_clean(self):
        ''' Clean unnecessary content to save tokens, except for the most recent turn.'''
        for msg in self.raw_msg[:-4]:
            content = msg.get('content', '')
            # Replace tool_result content with a placeholder if it's too long
            match_tool_result = re.search(r'<tool_result>(.*?)</tool_result>', content, re.DOTALL)
            if match_tool_result and len(match_tool_result.group(1)) > 20:
                content = re.sub(r'<tool_result>.*?</tool_result>', '<tool_result>（调用结果太长，已隐藏）</tool_result>', content, flags=re.DOTALL)
            
            # Replace user_input content with a placeholder if it's too long
            match_user_input = re.search(r'<user_input>(.*?)</user_input>', content, re.DOTALL)
            if match_user_input and len(match_user_input.group(1)) > 20:
                content = re.sub(r'<user_input>.*?</user_input>', '<user_input>（用户输入太长，已隐藏）</user_input>', content, flags=re.DOTALL)
            
            # Remove assistant <think>
            content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL)
            
            # Replace <direct_reply> with a placeholder
            match_direct_reply = re.search(r'<direct_reply>(.*?)</direct_reply>', content, re.DOTALL)
            if match_direct_reply and len(match_direct_reply.group(1)) > 20:
                content = re.sub(r'<direct_reply>.*?</direct_reply>', '<direct_reply>（回复太长，已隐藏）</direct_reply>', content, flags=re.DOTALL)
            
            msg['content'] = content
            
class ToolHandler():
    '''Extract, Execute tools. Return the results.'''
    def __init__(self, llm_config: dict, tool_schema: list[dict]):
        self.tool_map ={
            "read_sop": self.read_sop,
            "search_map": self.search_map,
            "get_divination": self.get_divination,
            "ask_user": self.ask_user,
        }
        # self.llm = llm(llm_config)
        self.tool_schema = tool_schema
        self.sop_cache: Dict[int, SOPLoader] = {}  # Cache parsed SOPs
        
    def parse_from_msg(self, msg: str) -> dict | None:
        '''Parse the tool call from the assistant message. Regex <tool_use>...</tool_use>.'''
        tool_use = re.search(r'<tool_use>(.*?)</tool_use>', msg, re.DOTALL)
        if tool_use:
            return json.loads(tool_use.group(1))
        return None
    
    def execute_tool(self, tool_call: dict) -> str:
        '''Execute the tool call and return the result.'''
        print('\n> Tool Calling 🔄\n')
        tool_name = tool_call.get('name')
        args = tool_call.get('parameters', {})
        res = self.tool_map[tool_name](**args) if tool_name in self.tool_map else f'Tool "{tool_name}" not found.'
        # return '\n<tool_result>\n' + res + '\n</tool_result>\n' + f'这是{tool_name}的调用结果，继续完成你的任务。'
        return res

    def read_sop(self, sop_id: int, step: int) -> str:
        '''Read SOP from ./mem/sop/{sop_id}.txt from a specific step.
            sop_id: SOP编号
            step: 步骤编号（从1开始）
        '''
        sop_path = MEM_DIR / 'sop' / f'{sop_id}.txt'
        
        # Use cache if available
        if sop_id not in self.sop_cache:
            if not sop_path.exists():
                return f'SOP文件不存在: {sop_path}'
            self.sop_cache[sop_id] = SOPLoader(sop_path)
        
        loader = self.sop_cache[sop_id]
        
        step_content = loader.get_step(step)
        if step_content is None:
            return f'步骤 {step} 不存在，该SOP共有 {loader.get_total_steps()} 步。'
        return step_content

    def search_map(self, start: str, end: str) -> str:
        '''A dummy tool to search the map.'''
        path = NavigationUtils.query_location_info(location_name=end, start_point=start)
        # res = self.llm.ask([
        #     {'role': 'user', 'content': NavigationUtils.prompt + '\n' + json.dumps(path, ensure_ascii=False)}
        # ], stream=False)
        res = json.dumps(path, ensure_ascii=False)
        return res

    def get_divination(self, sex: str, question: str) -> str:
        '''A dummy tool to get & analyze divination.'''
        divination = LiuYaoUtils.assemble_divination(sex, question)
        LiuYaoUtils.display_divination(divination)
        # res = self.llm.ask([
        #     {'role': 'user', 'content': LiuYaoUtils.prompt + '\n' + json.dumps(divination, ensure_ascii=False)}
        # ], stream=False)
        return json.dumps(divination, ensure_ascii=False)
    
    def ask_user(self, question: str) -> str:
        '''A dummy tool to ask user.'''
        user_input = input(f'[Tool] {question}\n>')
        return user_input

class ToolAgent():
    ''''An agent that can use tools.'''
    def __init__(self, llm_config: dict, system_prompt: str, sop_list: str, handler: ToolHandler, max_turns = 10, max_retries = 2):
        self.llm = llm(llm_config)
        self.work_mem = WorkMemory()
        self.tokens = 0
        self.cur_turn = 0
        self.system_prompt = system_prompt
        self.sop_list = sop_list
        self.handler = handler
        self.max_turns = max_turns
        self.max_retries = max_retries
        self.tool_use = None
        
    def run(self):
        '''Run the agent loop.'''
        
        while(self.cur_turn < self.max_turns):
            logger.info(f'=== Turn {self.cur_turn} ===')
            cur_input = self.get_user_input() if self.tool_use is None else self.handler.execute_tool(self.tool_use)
            for stream in self.chat(cur_input):
                print(stream, end='', flush=True)
            self.tool_use = self.handler.parse_from_msg(self.work_mem.raw_msg[-1]['content'])
            
            print("\n")
            # logger.debug('[CLEANED Mem Start]\n%s\n[CLEANED Mem End]', self.work_mem.readable_format(target='cleaned'))
            logger.debug('[RAW Mem Start]\n%s\n[RAW Mem End]', self.work_mem.readable_format())
            self.work_mem.auto_clean()
            
    def chat(self, user_input: str) -> Generator[str, None, str]:
        '''Single-turn chat with the user.'''
        if self.cur_turn % self.max_turns == 0:
            user_input = self.assemble_sys_prompt() + '\n' + user_input
        self.work_mem.add({'role': 'user', 'content': user_input})
        gen = ''
        turn_tokens = 0
        for attempt in range(self.max_retries + 1):
            gen = yield from self.llm.ask(self.work_mem.raw_msg)
            used_tokens = int(self.llm.last_usage_tokens or 0)
            turn_tokens += used_tokens
            self.tokens += used_tokens
            if gen:
                break
            if attempt < self.max_retries:
                retry_no = attempt + 1
                msg = f'LLM returned empty content. Retrying ({retry_no}/{self.max_retries})...'
                logger.warning(msg)
        print("\n")
        token_msg = f'Token usage - this turn: {turn_tokens}, total: {self.tokens}'
        logger.info(token_msg)
        self.work_mem.add({'role': 'assistant', 'content': gen})
        self.cur_turn += 1
        return gen
            
    def get_user_input(self) -> str:
        '''Get user input through any interface'''
        user_input = input('>')
        return '\n<user_input>\n' + user_input + '\n</user_input>\n'
    
    def assemble_sys_prompt(self) -> str:
        '''Assemble the system prompt with SOP list and tool schema.'''
        part1 = (
            "\n<system_instruction>\n" +
            self.system_prompt +
            "\n</system_instruction>\n"
        )
        part2 = (
            "\n<sop_list>\n" +
            self.sop_list +
            "\n</sop_list>\n"
        )
        part3 = (
            "\n<tool_schema>\n" +
            json.dumps(self.handler.tool_schema, ensure_ascii=False) +
            "\n</tool_schema>\n"
        )
        return part1 + part2 + part3

def main():
    llm_config_path = ASSETS_DIR / 'llm_config.json'
    with open(llm_config_path, 'r', encoding='utf-8') as f:
        llm_config = json.load(f)
    system_prompt_path = ASSETS_DIR / 'system_prompt.txt'
    with open(system_prompt_path, 'r', encoding='utf-8') as f:
        system_prompt = f.read()
    sop_list_path = MEM_DIR / 'sop_list.txt'
    with open(sop_list_path, 'r', encoding='utf-8') as f:
        sop_list = f.read()
    tool_schema_path = MEM_DIR / 'tool_schema.json'
    with open(tool_schema_path, 'r', encoding='utf-8') as f:
        tool_schema = json.load(f)
    handler = ToolHandler(llm_config[1], tool_schema=tool_schema)
    agent = ToolAgent(llm_config[0], system_prompt, sop_list, handler, max_turns=100)
    agent.run()
    
if __name__ == "__main__":
    main()