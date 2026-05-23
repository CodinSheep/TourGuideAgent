from llm import LLM
from logger import logger
from config import *
import json
import re
from datetime import datetime
from embedder import model, reranker
import numpy as np
import os
from rank_bm25 import BM25Okapi
import nltk
from nltk.tokenize import word_tokenize
import copy
import string
import random

# Keep two old class for longmemeval testing otherwise use unified Memory class
class LongMemory():
    ''' A simple long-term memory that stores all conversation history. It can recall relevant sessions based on cosine similarity.'''
    def __init__(self):
        self.emb_sessions: list[dict] = [] # session_id + date + embedding matrix + summary + raw messages list
        self.bm25 = None
        self.write_dir = MEM_DIR / 'user' / 'franxx'
    
    def _token(self, text: str) -> list[str]:
        return [t.lower() for t in word_tokenize(text)] if text else []
    
    def _get_chunk_msg(self, session_idx: int, chunk_idx: int) -> str:
        session = self.emb_sessions[session_idx]
        raw_msgs = session['raw_msg']
        msg_1 = raw_msgs[chunk_idx * 2]['content'] if chunk_idx * 2 < len(raw_msgs) else ''
        role_1 = raw_msgs[chunk_idx * 2]['role'].upper() if chunk_idx * 2 < len(raw_msgs) else ''
        msg_2 = raw_msgs[chunk_idx * 2 + 1]['content'] if chunk_idx * 2 + 1 < len(raw_msgs) else ''
        role_2 = raw_msgs[chunk_idx * 2 + 1]['role'].upper() if chunk_idx * 2 + 1 < len(raw_msgs) else ''
        chunk_msg = f"{role_1}: {msg_1}\n{role_2}: {msg_2}"
        return chunk_msg
    
    def _init_bm25(self):
        self.corpus_tokens = []
        self.corpus_idx_map = [] # map from corpus index to (session_idx, chunk_idx)
        for s_id, session in enumerate(self.emb_sessions):
            for msg_idx in range(0, len(session['raw_msg']), 2):
                c_id = msg_idx // 2
                chunk_msg = self._get_chunk_msg(s_id, c_id)
                chunk_token = self._token(chunk_msg)
                self.corpus_tokens.append(chunk_token)
                self.corpus_idx_map.append((s_id, c_id))
        self.bm25 = BM25Okapi(self.corpus_tokens)
    
    def reload(self):
        self.emb_sessions = []
        meta_path = f'{self.write_dir}/meta.jsonl'
        if not os.path.exists(meta_path):
            print(f'[Memory] meta file not found: {meta_path}')
            return
        with open(meta_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                session_meta = json.loads(line)
                session_id = session_meta['id']
                emb_path = f'{self.write_dir}/{session_id}.npy'
                if not os.path.exists(emb_path):
                    print(f'[Memory] embedding file missing: {emb_path}')
                    continue
                p_matrix = np.load(emb_path)
                self.emb_sessions.append({
                    'id': session_meta['id'],
                    'date': session_meta['date'],
                    'summary': session_meta['summary'],
                    'raw_msg': session_meta['raw_msg'],
                    'embedding': p_matrix
                })
        print(f'[Memory] Reloaded {len(self.emb_sessions)} sessions')
    
    def remember(self, session_id, date, summary, raw_msg_list):
        # Need to generate embedding for each chunk message in this session, save as embedding matrix of shape (num_chunks, embedding_dim)
        self.emb_sessions.append({'id': session_id, 'date': date, 'embedding': None, 'summary': summary, 'raw_msg': raw_msg_list})
        chunk_msg_list = []
        for idx in range(0, len(raw_msg_list), 2):
            chunk_msg = self._get_chunk_msg(len(self.emb_sessions) - 1, idx // 2)
            chunk_msg_list.append(chunk_msg)
        p_matrix = model.encode(chunk_msg_list)
        self.emb_sessions[-1]['embedding'] = p_matrix
        np.save(f'{self.write_dir}/{session_id}.npy', p_matrix)
        session_meta = {
            'id': session_id,
            'date': date,
            'summary': summary,
            'raw_msg': raw_msg_list
        }
        with open(f'{self.write_dir}/meta.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(session_meta, ensure_ascii=False) + '\n')
        
    def recall(self, query: str, top_k=5) -> str:
        '''Recall relevant sessions based on BM25 and RAG, then rerank with a cross-encoder. Return id + date + summary ** NO RAW MESSAGES**'''
        res_bm25 = self.bm25_recall(query, top_k=top_k*2)
        res_rag = self.rag_recall(query, top_k=top_k*2)
        # join bm25 and rag results by (session_idx, chunk_idx), keep both scores
        res_dict = {}
        for r in res_bm25:
            key = (r['session_idx'], r['chunk_idx'])
            res_dict[key] = {'session_idx': r['session_idx'], 'chunk_idx': r['chunk_idx'], 'chunk_msg': r['chunk_msg'], 'bm25_score': r['bm25_score'], 'rag_score': None}
        for r in res_rag:
            key = (r['session_idx'], r['chunk_idx'])
            if key in res_dict:
                res_dict[key]['rag_score'] = r['rag_score']
            else:
                res_dict[key] = {'session_idx': r['session_idx'], 'chunk_idx': r['chunk_idx'], 'chunk_msg': r['chunk_msg'], 'bm25_score': None, 'rag_score': r['rag_score']}
        res = list(res_dict.values())
        top_sessions = self.rerank(query, res, top_k=top_k)
        res = ''
        for s in top_sessions:
            this_session = self.emb_sessions[s['session_idx']]
            res += f"Session ID: {this_session['id']}\nDate: {this_session['date']}\nSummary:\n{this_session.get('summary', '')}\n\n"
        return res
   
    def bm25_recall(self, query: str, top_k=5):
        if self.bm25 is None:
            self._init_bm25()
        q_tokens = self._token(query)
        scores = self.bm25.get_scores(q_tokens) # type: ignore
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []
        while len(results) < top_k and ranked_idx:
            i = ranked_idx.pop(0)
            session_idx, chunk_idx = self.corpus_idx_map[i]
            if session_idx in [results_item['session_idx'] for results_item in results]:
                continue
            results.append({
                'session_idx': session_idx,
                'chunk_idx': chunk_idx,
                'chunk_msg': self._get_chunk_msg(session_idx, chunk_idx),
                'bm25_score': float(scores[i]),
            })
        return results
    
    def rag_recall(self, query:str, top_k=5):
        q_embedding = model.encode_queries([query])
        session_scores = []
        for idx, session in enumerate(self.emb_sessions):
            emb = session['embedding']
            similarity_scores = (q_embedding @ emb.T).flatten()
            best_idx = int(np.argmax(similarity_scores))
            best_score = float(similarity_scores[best_idx])
            session_scores.append({
                'session_idx': idx,
                'chunk_idx': best_idx,
                'chunk_msg': self._get_chunk_msg(idx, best_idx),
                'rag_score': best_score,
            })
            
        top_sessions = sorted(session_scores, key=lambda x: x['rag_score'], reverse=True)[:top_k]
        return top_sessions
    
    def rerank(self, query: str, top_sessions, top_k=5):
        rerank_candidates = top_sessions
        # print()
        # for c in rerank_candidates:
        #     this_session = self.emb_sessions[c['session_idx']]
        #     print(this_session['id'], ' ', c['score'])

        # 计算重排序分数
        sentence_pairs: list[tuple[str, str]] = [(query, str(c['chunk_msg'])) for c in rerank_candidates]
        try:
            rerank_raw_scores = reranker.compute_score(sentence_pairs, normalize=True)
            if rerank_raw_scores is None:
                rerank_scores = [0.0 for _ in rerank_candidates]
            else:
                rerank_scores = np.atleast_1d(rerank_raw_scores).astype(float).tolist()
        except AttributeError as e:
            # Fallback when reranker dependencies are incompatible (e.g. transformers major mismatch)
            if 'prepare_for_model' in str(e):
                print('\n[Warn] Reranker skipped due to dependency mismatch. Falling back to retrieval score order.')
                rerank_scores = [float(c['bm25_score']) for c in rerank_candidates]
            else:
                raise

        for c, score in zip(rerank_candidates, rerank_scores):
            c['rerank_score'] = float(score)

        # 按重排序分数排序后，按 session 去重并保留 top_k。
        reranked_candidates = sorted(rerank_candidates, key=lambda x: x['rerank_score'], reverse=True)
        reranked_top_sessions = []
        seen_session_idx = set()
        for item in reranked_candidates:
            session_idx = item['session_idx']
            if session_idx in seen_session_idx:
                continue
            seen_session_idx.add(session_idx)
            reranked_top_sessions.append(item)
            if len(reranked_top_sessions) >= top_k:
                break
        
        # for s in reranked_top_sessions:
        #     this_session = self.emb_sessions[s['session_idx']]
        #     print(this_session['id'], ' ', s['rerank_score'], ' ', s['score'])
            
        return reranked_top_sessions
    
    def llm_filter(self, question: str, time: str, top_sessions):
        llm = LLM(config=LLM_CONFIG['deepseek'], model='deepseek-reasoner')
        sys_prompt = '''
            You are a helpful assistant for filtering relevant conversation sessions.
            Given a user question and several summarized conversation sessions, you need to determine which sessions are relevant to the question.
            Return the ids of the relevant sessions in a list. Only return the ids, no explanation needed.
            e.g. if session 1 and session 3 are relevant, return [1, 3].
        '''
        question = f'[Current Date] {time}\n\nQuestion: {question}'
        session_str = ''
        for idx, s in enumerate(top_sessions):
            this_session = self.emb_sessions[s['session_idx']]
            session_str += f"## Session {idx + 1} {this_session['date']}\nSummary:\n{this_session['summary']}\n\n"
        user_prompt = f"{question}\n\n{session_str}\n\n"
        msg = [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': user_prompt}]
        res = llm.ask(msgs=msg, stream=False, temperature=0.0)
        relevant_ids = re.findall(r'\b\d+\b', res.get('content', ''))
        relevant_ids = [int(i) - 1 for i in relevant_ids]
        print(f'LLM filter relevant session ids: {relevant_ids}')
        return [top_sessions[i] for i in relevant_ids if i < len(top_sessions)]
    
    def clear(self):
        self.emb_sessions = []
        self.bm25 = None
        self.corpus_tokens = []
        self.corpus_idx_map = []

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
    
    def clear(self):
        self.raw_msg = []
        self.cur_context_length = 0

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

class Memory:
    '''Unified memory: work memory + long-term memory.'''

    def __init__(self, max_context_length: int = 10_000):
        # Long memory
        self.emb_sessions: list[dict] = []  # session_id + date + embedding matrix + summary + raw messages list
        self.bm25 = None
        self.corpus_tokens = []
        self.corpus_idx_map = []
        self.write_dir = MEM_DIR / 'user' / 'franxx'
        self.write_dir.mkdir(parents=True, exist_ok=True)
        self.user_profile_path = self.write_dir / 'profile.md'
        self.user_profile_path.touch(exist_ok=True)

        # Work memory
        self.raw_msg: list[dict] = []
        self.prompt = '''
            [System Prompt]
            At the end of your next response, generate a structured memory summary.

            The summary must follow this structure:

            <summary>
            # User Profile
            - Provide the updated user profile after considering the current session.
            - You may revise, remove, or replace outdated profile items from the existing system memory.
            - Do not keep outdated profile information.

            # Historical Event Trajectory
            - Only list new events that happened in the current session.
            - **DO NOT** repeat old historical events already present in the system memory.

            # Current State
            - Only list the latest ongoing tasks or unresolved state after the current session.
            - If there is no ongoing task, write "- None".
            </summary>

            **Note**:
            The summary must be returned inside the <summary> tags.
            Every summary item must start with "-". Do not use numbered lists.
        '''
        self.cur_context_length = 0
        self.compact_threshold = max_context_length * 0.8
        
        self.reload()

    # ======================
    # Work memory methods
    # ======================

    def add(self, msg: dict):
        self.raw_msg.append(msg)

    def readable_format(self, msg_list: list[dict], num: int = 0) -> str:
        '''Format messages into a human-readable multi-line string. num specifies how many recent messages to include. if num=0, include all.'''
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
        if self.cur_context_length < self.compact_threshold:
            return
        if not self.raw_msg or self.raw_msg[-1].get('role') != 'user':
            return
        self.raw_msg[-1]['content'] += '\n\n' + self.prompt
        logger.info('Auto-dream triggered. Added compression prompt to the latest user message.')

    def _clean_msg_for_long_memory(self, msg_list: list[dict]) -> list[dict]:
        clean_msgs = []
        for msg in msg_list:
            role = msg.get('role')
            # Skip system messages and tool results
            if role in {'system', 'tool'}:
                continue
            # Skip assistant tool-calling messages
            if role == 'assistant' and msg.get('tool_calls'):
                continue
            new_msg = copy.deepcopy(msg)
            content = new_msg.get('content', '')
            if isinstance(content, str):
                # Remove auto-dream prompt
                content = content.replace('\n\n' + self.prompt, '')
                # Remove summary block
                content = re.sub(
                    r'\n*<summary>[\s\S]*?</summary>\s*',
                    '',
                    content,
                    flags=re.IGNORECASE
                ).rstrip()
                new_msg['content'] = content
            # Skip empty messages
            if not new_msg.get('content'):
                continue
            clean_msgs.append(new_msg)
        return clean_msgs

    def _gen_session_id(self, length=8):
        chars = string.ascii_lowercase + string.digits

        while True:
            session_id = ''.join(random.choices(chars, k=length))

            if not os.path.exists(f'{self.write_dir}/{session_id}.npy'):
                return session_id
    
    def _split_system_prompt_and_summary(self, system_content: str) -> tuple[str, str]:
        marker_match = re.search(r'\n\n# User Profile\b|\n\n# 用户画像\b', system_content)
        if not marker_match:
            return system_content.rstrip(), ''
        base_prompt = system_content[:marker_match.start()].rstrip()
        old_summary = system_content[marker_match.start():].strip()
        return base_prompt, old_summary

    def _parse_summary_sections(self, summary_text: str) -> dict[str, list[str]]:
        sections = {
            'User Profile': [],
            'Historical Event Trajectory': [],
            'Current State': []
        }
        current_section = None
        title_map = {
            'User Profile': 'User Profile',
            'Historical Event Trajectory': 'Historical Event Trajectory',
            'Current State': 'Current State',
            '用户画像': 'User Profile',
            '历史事件轨迹': 'Historical Event Trajectory',
            '当前状态': 'Current State'
        }

        for line in summary_text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue

            header_match = re.match(r'^#+\s*(.+?)\s*$', stripped)
            if header_match:
                title = header_match.group(1).strip()
                current_section = title_map.get(title)
                continue

            if current_section is not None:
                stripped = re.sub(r'^\d+[\.\)]\s+', '- ', stripped)
                if not stripped.startswith('-'):
                    stripped = '- ' + stripped
                sections[current_section].append(stripped)

        return sections
    
    def _dedup_summary_items(self, items: list[str]) -> list[str]:
        seen = set()
        deduped = []
        for item in items:
            normalized = re.sub(r'\s+', ' ', item.strip())
            if normalized in seen:
                continue
            seen.add(normalized)
            deduped.append(item)
        return deduped
    
    def _merge_summary_sections(self, old_summary: str, new_summary: str) -> str:
        old_sections = self._parse_summary_sections(old_summary)
        new_sections = self._parse_summary_sections(new_summary)

        merged = {
            'User Profile': new_sections['User Profile'] or old_sections['User Profile'],
            'Historical Event Trajectory': self._dedup_summary_items(
                old_sections['Historical Event Trajectory'] + new_sections['Historical Event Trajectory']
            ),
            'Current State': new_sections['Current State'] or old_sections['Current State']
        }

        parts = []
        for section in ['User Profile', 'Historical Event Trajectory', 'Current State']:
            parts.append(f'# {section}')
            parts.extend(merged[section] if merged[section] else ['- None'])
            parts.append('')

        return '\n'.join(parts).strip()

    def _update_user_profile(self, summary_text: str):
        res = self._parse_summary_sections(summary_text)
        user_profile = res.get('User Profile', [])
        if not user_profile:
            return
        new_profile = '# User Profile\n'
        for item in user_profile:
            new_profile += f'{item}\n'
        with open(self.user_profile_path, 'w') as f:
            f.write(new_profile)
        self.user_profile = new_profile

    def auto_compact(self):
        if self.cur_context_length < self.compact_threshold:
            return
        if not self.raw_msg or self.raw_msg[-1].get('role') != 'assistant':
            return

        assistant_content = self.raw_msg[-1].get('content', '')
        summary_match = re.search(r'<summary>([\s\S]*?)</summary>', assistant_content, re.IGNORECASE)
        summary_text = summary_match.group(1).strip() if summary_match else ''
        if not summary_text:
            return

        marker_match = re.search(r'\n#+\s*Current State\b|\n#+\s*当前状态\b', summary_text)
        clean_summary = summary_text
        if marker_match:
            clean_summary = summary_text[:marker_match.start()].rstrip()
        
        clean_raw_msg = self._clean_msg_for_long_memory(self.raw_msg)
        if not clean_raw_msg:
            return

        session_id = self._gen_session_id()
        date = datetime.now().strftime('%Y/%m/%d (%a) %H:%M')

        self.remember(
            session_id=session_id,
            date=date,
            summary=clean_summary,
            raw_msg_list=clean_raw_msg
        )
        logger.info(f'Work memory compacted into long memory session: {session_id}')

        system_msg = next((m for m in self.raw_msg if m.get('role') == 'system'), None)
        if system_msg is not None and isinstance(system_msg.get('content'), str):
            base_prompt, old_summary = self._split_system_prompt_and_summary(system_msg['content'])
            merged_summary = self._merge_summary_sections(old_summary, summary_text)
            self._update_user_profile(merged_summary)
            system_msg['content'] = base_prompt.rstrip() + '\n\n' + merged_summary
            self.raw_msg = [system_msg]
        else:
            self.raw_msg = []

        self.cur_context_length = 0

    def clear_work_memory(self):
        self.raw_msg = []
        self.cur_context_length = 0

    # ======================
    # Long memory methods
    # ======================

    def _token(self, text: str) -> list[str]:
        return [t.lower() for t in word_tokenize(text)] if text else []

    def _get_chunk_msg(self, session_idx: int, chunk_idx: int) -> str:
        session = self.emb_sessions[session_idx]
        raw_msgs = session['raw_msg']

        msg_1 = raw_msgs[chunk_idx * 2]['content'] if chunk_idx * 2 < len(raw_msgs) else ''
        role_1 = raw_msgs[chunk_idx * 2]['role'].upper() if chunk_idx * 2 < len(raw_msgs) else ''

        msg_2 = raw_msgs[chunk_idx * 2 + 1]['content'] if chunk_idx * 2 + 1 < len(raw_msgs) else ''
        role_2 = raw_msgs[chunk_idx * 2 + 1]['role'].upper() if chunk_idx * 2 + 1 < len(raw_msgs) else ''

        chunk_msg = f"{role_1}: {msg_1}\n{role_2}: {msg_2}"
        return chunk_msg

    def _init_bm25(self):
        self.corpus_tokens = []
        self.corpus_idx_map = []

        for s_id, session in enumerate(self.emb_sessions):
            for msg_idx in range(0, len(session['raw_msg']), 2):
                c_id = msg_idx // 2
                chunk_msg = self._get_chunk_msg(s_id, c_id)
                chunk_token = self._token(chunk_msg)

                self.corpus_tokens.append(chunk_token)
                self.corpus_idx_map.append((s_id, c_id))

        self.bm25 = BM25Okapi(self.corpus_tokens)

    def reload(self):
        with open(self.user_profile_path, 'r', encoding='utf-8') as f:
            self.user_profile = f.read()
            
        self.bm25 = None
        self.emb_sessions = []

        meta_path = f'{self.write_dir}/meta.jsonl'

        if not os.path.exists(meta_path):
            print(f'[Memory] meta file not found: {meta_path}')
            return

        with open(meta_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                session_meta = json.loads(line)
                session_id = session_meta['id']
                emb_path = f'{self.write_dir}/{session_id}.npy'

                if not os.path.exists(emb_path):
                    print(f'[Memory] embedding file missing: {emb_path}')
                    continue

                p_matrix = np.load(emb_path)

                self.emb_sessions.append({
                    'id': session_meta['id'],
                    'date': session_meta['date'],
                    'summary': session_meta['summary'],
                    'raw_msg': session_meta['raw_msg'],
                    'embedding': p_matrix
                })

        print(f'[Memory] Reloaded {len(self.emb_sessions)} sessions')

    def remember(self, session_id, date, summary, raw_msg_list):
        '''
        Generate embedding for each chunk message in this session.
        Save embedding matrix as .npy.
        Save metadata to meta.jsonl.
        '''
        self.write_dir.mkdir(parents=True, exist_ok=True)

        self.emb_sessions.append({
            'id': session_id,
            'date': date,
            'embedding': None,
            'summary': summary,
            'raw_msg': raw_msg_list
        })

        chunk_msg_list = []

        for idx in range(0, len(raw_msg_list), 2):
            chunk_msg = self._get_chunk_msg(len(self.emb_sessions) - 1, idx // 2)
            chunk_msg_list.append(chunk_msg)

        p_matrix = model.encode(chunk_msg_list)

        self.emb_sessions[-1]['embedding'] = p_matrix

        np.save(f'{self.write_dir}/{session_id}.npy', p_matrix)

        session_meta = {
            'id': session_id,
            'date': date,
            'summary': summary,
            'raw_msg': raw_msg_list
        }

        with open(f'{self.write_dir}/meta.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(session_meta, ensure_ascii=False) + '\n')

        # New session added, old BM25 index is stale.
        self.bm25 = None

    def recall(self, query: str, top_k=5) -> str:
        '''Recall relevant sessions based on BM25 and RAG, then rerank with a cross-encoder. Return id + date + summary, no raw messages.'''
        if not self.emb_sessions:
            return 'No relevant information found'
        
        res_bm25 = self.bm25_recall(query, top_k=top_k * 2)
        res_rag = self.rag_recall(query, top_k=top_k * 2)

        # Join bm25 and rag results by (session_idx, chunk_idx), keep both scores.
        res_dict = {}

        for r in res_bm25:
            key = (r['session_idx'], r['chunk_idx'])
            res_dict[key] = {
                'session_idx': r['session_idx'],
                'chunk_idx': r['chunk_idx'],
                'chunk_msg': r['chunk_msg'],
                'bm25_score': r['bm25_score'],
                'rag_score': None
            }

        for r in res_rag:
            key = (r['session_idx'], r['chunk_idx'])

            if key in res_dict:
                res_dict[key]['rag_score'] = r['rag_score']
            else:
                res_dict[key] = {
                    'session_idx': r['session_idx'],
                    'chunk_idx': r['chunk_idx'],
                    'chunk_msg': r['chunk_msg'],
                    'bm25_score': None,
                    'rag_score': r['rag_score']
                }

        res = list(res_dict.values())
        top_sessions = self.rerank(query, res, top_k=top_k)

        output = ''

        for s in top_sessions:
            this_session = self.emb_sessions[s['session_idx']]
            summary_text = this_session.get('summary', '')
            summary = self._parse_summary_sections(summary_text)
            historical_events = summary.get('Historical Event Trajectory', [])
            event_text = '\n'.join(historical_events) if historical_events else '- None'
            output += (
                f"Session ID: {this_session['id']}\n"
                f"Date: {this_session['date']}\n"
                f"Summary:\n{event_text}\n\n"
            )

        return output

    def bm25_recall(self, query: str, top_k=5):
        if self.bm25 is None:
            self._init_bm25()

        q_tokens = self._token(query)
        scores = self.bm25.get_scores(q_tokens) # type: ignore

        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []

        while len(results) < top_k and ranked_idx:
            i = ranked_idx.pop(0)
            session_idx, chunk_idx = self.corpus_idx_map[i]

            if session_idx in [results_item['session_idx'] for results_item in results]:
                continue

            results.append({
                'session_idx': session_idx,
                'chunk_idx': chunk_idx,
                'chunk_msg': self._get_chunk_msg(session_idx, chunk_idx),
                'bm25_score': float(scores[i]),
            })

        return results

    def rag_recall(self, query: str, top_k=5):
        q_embedding = model.encode_queries([query])
        session_scores = []

        for idx, session in enumerate(self.emb_sessions):
            emb = session['embedding']

            if emb is None or len(emb) == 0:
                continue

            similarity_scores = (q_embedding @ emb.T).flatten()
            best_idx = int(np.argmax(similarity_scores))
            best_score = float(similarity_scores[best_idx])

            session_scores.append({
                'session_idx': idx,
                'chunk_idx': best_idx,
                'chunk_msg': self._get_chunk_msg(idx, best_idx),
                'rag_score': best_score,
            })

        top_sessions = sorted(session_scores, key=lambda x: x['rag_score'], reverse=True)[:top_k]
        return top_sessions

    def rerank(self, query: str, top_sessions, top_k=5):
        rerank_candidates = top_sessions

        sentence_pairs: list[tuple[str, str]] = [
            (query, str(c['chunk_msg'])) for c in rerank_candidates
        ]

        try:
            rerank_raw_scores = reranker.compute_score(sentence_pairs, normalize=True)

            if rerank_raw_scores is None:
                rerank_scores = [0.0 for _ in rerank_candidates]
            else:
                rerank_scores = np.atleast_1d(rerank_raw_scores).astype(float).tolist()

        except AttributeError as e:
            # Fallback when reranker dependencies are incompatible.
            if 'prepare_for_model' in str(e):
                print('\n[Warn] Reranker skipped due to dependency mismatch. Falling back to retrieval score order.')

                rerank_scores = []
                for c in rerank_candidates:
                    bm25_score = c.get('bm25_score')
                    rag_score = c.get('rag_score')

                    if bm25_score is not None:
                        rerank_scores.append(float(bm25_score))
                    elif rag_score is not None:
                        rerank_scores.append(float(rag_score))
                    else:
                        rerank_scores.append(0.0)
            else:
                raise

        for c, score in zip(rerank_candidates, rerank_scores):
            c['rerank_score'] = float(score)

        reranked_candidates = sorted(
            rerank_candidates,
            key=lambda x: x['rerank_score'],
            reverse=True
        )

        reranked_top_sessions = []
        seen_session_idx = set()

        for item in reranked_candidates:
            session_idx = item['session_idx']

            if session_idx in seen_session_idx:
                continue

            seen_session_idx.add(session_idx)
            reranked_top_sessions.append(item)

            if len(reranked_top_sessions) >= top_k:
                break

        return reranked_top_sessions

    def read_session(self, sid_list):
        '''Read full messages of sessions by session ids.'''
        output = ''

        for sid in sid_list:
            session = next((s for s in self.emb_sessions if s['id'] == sid), None)
            if session is None:
                continue
            output += f"# Session ID: {session['id']}\nDate: {session['date']}\nMessages:\n"
            for msg in session['raw_msg']:
                role = msg.get('role', 'unknown').upper()
                content = msg.get('content', '')
                output += f"== {role} ==\n{content}\n"
            output += '\n'

        return output
    
    def clear_long_memory(self):
        self.emb_sessions = []
        self.bm25 = None
        self.corpus_tokens = []
        self.corpus_idx_map = []

    def clear_all(self):
        self.clear_work_memory()
        self.clear_long_memory()
    
def main():
    '''The following code is just for testing the memory module on the LongMemEval benchmark'''
    data_path = DATA_DIR / 'longmemeval_oracle.json'
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    summary_path = DATA_DIR / 'sessions_summary.json'
    with open(summary_path, 'r') as f:
        sessions_summary = json.load(f)
    
    # oracle_path = DATA_DIR / 'longmemeval_oracle.json'
    # with open(oracle_path, 'r') as f:
    #     oracle_data = json.load(f)
    # qid2oracle = {d['question_id']: d['haystack_session_ids'] for d in oracle_data}
    
    work_mem = WorkMemory(LLM(config=LLM_CONFIG['deepseek'], model='deepseek-chat'))
    results = []
    
    # succ = 0
    
    long_mem = LongMemory()
    for i, task in enumerate(data):
        print(f'\rProcessing task {i + 1}/{len(data)}', end='')
        work_mem.clear()
        long_mem.clear()
        question = task['question']
        for idx, id in enumerate(task['haystack_session_ids']):
            emb_path = f'{DATA_DIR}/sessions_emb/{id}.npy'
            if not os.path.exists(emb_path):
                print(f'Embedding file not found for session {id}, quit.')
                exit(1)
            emb = np.load(emb_path)
            summary = next((s['summary'] for s in sessions_summary if s['id'] == id), '')
            long_mem.emb_sessions.append({'id': id, 'date': task['haystack_dates'][idx], 'embedding': emb, 'raw_msg': task['haystack_sessions'][idx], 'summary': summary})
        # res_bm25 = long_mem.bm25_recall(question, top_k=10)
        # res_rag = long_mem.rag_recall(question, top_k=10)
        # # join bm25 and rag results by (session_idx, chunk_idx), keep both scores
        # res_dict = {}
        # for r in res_bm25:
        #     key = (r['session_idx'], r['chunk_idx'])
        #     res_dict[key] = {'session_idx': r['session_idx'], 'chunk_idx': r['chunk_idx'], 'chunk_msg': r['chunk_msg'], 'bm25_score': r['bm25_score'], 'rag_score': None}
        # for r in res_rag:
        #     key = (r['session_idx'], r['chunk_idx'])
        #     if key in res_dict:
        #         res_dict[key]['rag_score'] = r['rag_score']
        #     else:
        #         res_dict[key] = {'session_idx': r['session_idx'], 'chunk_idx': r['chunk_idx'], 'chunk_msg': r['chunk_msg'], 'bm25_score': None, 'rag_score': r['rag_score']}
        # res = list(res_dict.values())
        # top_sessions = long_mem.rerank(question, res, top_k=5)
        # top_sessions = long_mem.llm_filter(question, task['question_date'], res)
        
        # for oracle test, directly use the sessions in the oracle without retrieval or reranking
        top_sessions = [{'session_idx': idx} for idx in range(len(long_mem.emb_sessions))]
        
        top_sessions = sorted(top_sessions, key=lambda x: x['session_idx']) # sort by session index to maintain chronological order
        
        # recall_oracle = [long_mem.emb_sessions[s['session_idx']]['id'] for s in top_sessions if any('has_answer' in msg for msg in long_mem.emb_sessions[s['session_idx']]['raw_msg'])]
        # oracle_ids = qid2oracle.get(task['question_id'], [])
        # recall_oracle = set(recall_oracle)
        # oracle_ids = set(oracle_ids)
        # if recall_oracle == oracle_ids:
        #     succ += 1
        # print(f'{task["question_id"]} {len(recall_oracle)}/{len(oracle_ids)} {"✅" if recall_oracle == oracle_ids else "❌"}') 
        # print(f'  - {recall_oracle}')
        # print(f'  - {oracle_ids}')
        # print()
            
        # # extract and merge user profiles from all sessions with renumbering
        # all_profile_items = []
        # for s in top_sessions:
        #     this_session = long_mem.emb_sessions[s['session_idx']]
        #     summary = this_session.get('summary', '')
        #     # handle None, empty string, and non-string types
        #     if not summary or not isinstance(summary, str):
        #         continue
        #     summary = summary.strip()
        #     if not summary:
        #         continue
        #     m = re.search(r"#\s*User\s*Profile(.*?)(?=#\s*Key\s*Events|$)", summary, re.IGNORECASE | re.DOTALL)
        #     if m:
        #         profile_text = m.group(1).strip()
        #         # extract numbered items: "1. xxx", "2. yyy", etc.
        #         items = re.findall(r'^\s*\d+\.\s*(.+)$', profile_text, re.MULTILINE)
        #         all_profile_items.extend(items)
        
        # # deduplicate profile items while preserving order
        # seen = set()
        # deduped_items = []
        # for item in all_profile_items:
        #     item_lower = item.lower().strip()
        #     if item_lower not in seen:
        #         seen.add(item_lower)
        #         deduped_items.append(item)
        
        # build sys_prompt with merged user profiles first
        sys_prompt = ('You are a helpful assistant. Answer the user question concisely.' + 
                        f'\n[Current Date] {task["question_date"]}\n\n')
        # if deduped_items:
        #     sys_prompt += '# User Profile\n'
        #     for i, item in enumerate(deduped_items, 1):
        #         sys_prompt += f"{i}. {item}\n"
        #     sys_prompt += '\n'
        sys_prompt += '# Conversation History\n'
        for idx, s in enumerate(top_sessions):
            this_session = long_mem.emb_sessions[s['session_idx']]
            sys_prompt += f"## Session {idx + 1} {this_session['date']}\n"
            for msg in this_session['raw_msg']:
                sys_prompt += f"== {msg['role'].upper()} ==\n{msg['content']}\n\n"
        work_mem.add({'role': 'system', 'content': sys_prompt})
        work_mem.add({'role': 'user', 'content': task['question_date'] + '\n' + question})
        res = work_mem.llm.ask(msgs=work_mem.raw_msg, stream=False, temperature=0.0, max_tokens=300)
        results.append({'question_id': task['question_id'], 'hypothesis': res['content']})
        
    # print(f'\nRecall success rate: {succ}/{len(data)} = {succ / len(data):.2%}')
    
    results_path = DATA_DIR / 'hypotheses.jsonl'
    with open(results_path, 'w') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
    print(f'Results saved to {results_path}')
            
if __name__ == '__main__':    
    main()
