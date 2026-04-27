from .llm import LLM
from .logger import logger
from .config import *
import json
import re
from datetime import datetime   
from .navigation import NavigationUtils

class WorkMemory():
    ''' A simple message list '''
    def __init__(self, llm: LLM, max_context_length: int = 4_000):
        self.raw_msg : list[dict] = []
        self.llm = llm
        self.prompt = '''
            [系统提示]
            在下一次回复的末尾，请将之前的对话内容进行压缩总结，生成一个简洁的摘要。
            你要提取用户的需求、助手的响应、工具调用情况，以及当前对话的状态等信息。
            必须符合如下结构
            格式示例：
            <summary>
            # 用户画像
            这里是用户的个人画像
            # 历史事件轨迹
            1. 用户提出过需求A，助手调用工具1/2/3/...完成
            2. 用户提出过需求B，助手调用工具...完成
            3. ……
            # 当前状态
            1. 当前正在进行的任务A
            2. 当前正在进行的任务B
            3. ……
            </summary>
            **注意**：摘要必须放在<summary>标签内返回。
            请保留系统提示词中旧的**用户画像**和**历史事件**，直接将新的画像和事件追加在对应部分的后面，保持连续和完整。
        '''
        self.cur_context_length = 0
        self.compact_threshold = max_context_length * 0.8

    def add(self, msg: dict):
        self.raw_msg.append(msg)
        
    def readable_format(self, msg_list: list[dict], num: int = 0) -> str:
        '''Format work memory into a human-readable multi-line string. num specifies how many recent messages to include. if num=0, include all.'''
        lines = []
        if num > 0:
            start = len(msg_list) - num
            msg_list = msg_list[-num:]
        else:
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
        '''Remind the LLM to compact the conversation.'''
        if self.cur_context_length < self.compact_threshold:
            return
        self.raw_msg[-1]['content'] += '\n\n' + self.prompt
        logger.info('Auto-dream triggered. Added compression prompt to the latest message.')

    def auto_compact(self):
        '''Save the current conversation to a timestamped file and clear the raw_msg. Reset the context length.'''
        if self.cur_context_length < self.compact_threshold:
            return
        if not self.raw_msg:
            return
        if self.raw_msg[-1].get('role') != 'assistant':
            return
        summary = re.search(r'<summary>([\s\S]*?)</summary>', self.raw_msg[-1].get('content', ''), re.IGNORECASE)
        summary_text = summary.group(1).strip() if summary else ''
        if not summary_text:
            return
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'work_memory_{timestamp}.json'
        dir_path = MEM_DIR / 'user'
        dir_path.mkdir(parents=True, exist_ok=True)
        file_path = dir_path / filename
        with file_path.open('w', encoding='utf-8') as f:
            f.write(json.dumps(self.raw_msg, ensure_ascii=False, indent=2))
        logger.info(f'Work memory compacted and saved to {file_path}.')
        system_content = self.raw_msg[0].get('content', '')
        if isinstance(system_content, str):
            # Remove old appended summary section before adding a new one.
            marker_match = re.search(r'\n\n# 用户画像\b', system_content)
            if marker_match:
                system_content = system_content[:marker_match.start()]
            self.raw_msg[0]['content'] = system_content.rstrip() + f'\n\n{summary_text}'
        self.raw_msg = self.raw_msg[:1]
        self.cur_context_length = 0

    def auto_retrieve(self, user_input) -> str:
        '''Extract retrieval keywords from the latest user input and find matching fact files.'''
        deity_list = NavigationUtils.get_deity_list()
        msg = [
            {"role": "system", "content": NavigationUtils.deity_prompt + '\n\n以下是候选列表：\n\n' + json.dumps(deity_list, ensure_ascii=False, indent=2)},
            {"role": "user", "content": f"用户输入: {user_input}"}
        ]
        res = self.llm.ask(msgs=msg, stream=False)
        candidates = self.llm.parse_candidate_json(res.get('content', ''))
        res = ''
        if not candidates:
            # TODO: fallback, bm25 & rag
            pass
        else:
            deity_infos = NavigationUtils.get_deity_info(candidates)
            res += NavigationUtils.format_retrieved_deities(deity_infos)
            logger.info(f'Auto-retrieve candidates: {candidates}')
        if res:
            res = '[系统提示]\n以下为根据用户输入自动召回的相关信息，供参考：\n\n' + res
        return res
