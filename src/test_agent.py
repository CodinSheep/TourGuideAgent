from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional, Any

from .llm import LLM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST_TASK_PATH = PROJECT_ROOT / 'assets' / 'test.json'

def load_test_spec(test_file: Path = DEFAULT_TEST_TASK_PATH) -> dict:
    '''Load structured test specification from JSON.'''
    if not test_file.exists():
        return {'evaluation_schema': {}, 'test_cases': []}

    with test_file.open('r', encoding='utf-8') as handle:
        data = json.load(handle)

    evaluation_schema = data.get('evaluation_schema') or {}
    test_cases = data.get('test_cases') or []
    return {
        'evaluation_schema': evaluation_schema,
        'test_cases': test_cases,
    }


def flatten_test_tasks(test_spec: dict) -> list[dict]:
    '''Flatten grouped test cases into a linear queue of tasks.'''
    flattened: list[dict] = []
    for case_index, case in enumerate(test_spec.get('test_cases', [])):
        category = case.get('类别', f'case-{case_index + 1}')
        score_rules = case.get('打分规则', [])
        tasks = case.get('任务', [])
        for task_index, task in enumerate(tasks):
            flattened.append({
                'category': category,
                'score_rules': score_rules,
                'task': task,
                'case_index': case_index,
                'task_index': task_index,
            })
    return flattened


def build_prompt_from_task(task_entry: dict, evaluation_schema: dict) -> str:
    '''Build a scenario prompt for the tourist agent.'''
    dims = task_entry.get('score_rules', [])
    dim_descriptions = []
    dimensions = (evaluation_schema.get('dimensions') or {}) if isinstance(evaluation_schema, dict) else {}
    for dim in dims:
        dim_info = dimensions.get(dim, {})
        desc = dim_info.get('description', '')
        dim_descriptions.append(f'{dim}：{desc}' if desc else dim)

    lines = [
        f'测试类别：{task_entry.get("category", "")}',
        f'测试任务：{task_entry.get("task", "")}',
    ]
    if dim_descriptions:
        lines.append('关注维度：' + '；'.join(dim_descriptions))
    return '\n'.join(lines)


def extract_json_object(text: str) -> dict[str, Any]:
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


class TouristTestAgent:
    '''Mock tourist agent that generates user inputs from test tasks.'''
    def __init__(
        self,
        llm: LLM,
        evaluator_llm: LLM | None = None,
        test_file: Path = DEFAULT_TEST_TASK_PATH,
        role_prompt: str = '',
        categories: list[str] | None = None,
        show_progress: bool = True,
    ):
        self.llm = llm
        self.evaluator_llm = evaluator_llm or llm
        self.test_file = test_file
        self.test_spec = load_test_spec(test_file)
        all_tasks = flatten_test_tasks(self.test_spec)
        self.categories = categories or []
        if self.categories:
            selected = set(self.categories)
            self.test_tasks = [task for task in all_tasks if task.get('category') in selected]
        else:
            self.test_tasks = all_tasks
        self.show_progress = show_progress
        self.role_prompt = role_prompt.strip() or (
            '你是来道观参观的游客。\n'
            '你会根据测试任务发起咨询，并在看到导览助手回复后继续自然追问。\n'
            '规则：\n'
            '1. 只输出游客下一句，不要解释，不要分角色。\n'
            '2. 只围绕当前测试任务推进，不要主动切换到无关任务。\n'
            '3. 如果所有测试任务都完成了，输出 /exit。\n'
            '4. 尽可能像真实游客，语气自然简短。'
        )
        self.history: list[dict] = [
            {'role': 'system', 'content': self.role_prompt},
        ]
        self.records: list[dict] = []
        self.active_record: dict | None = None
        self.current_task_index = 0
        self.last_assistant_msg = ''
        self.initialized = False

    def _task_progress_text(self, task_entry: dict) -> str:
        total = len(self.test_tasks)
        current = self.current_task_index + 1
        category = task_entry.get('category', '')
        return f'[Test Progress] {current}/{total} | 类别: {category}'

    def _current_task(self) -> Optional[dict]:
        if not self.test_tasks:
            return None
        if self.current_task_index >= len(self.test_tasks):
            return None
        return self.test_tasks[self.current_task_index]

    def _advance_task(self):
        self.current_task_index += 1

    def _finalize_active_record(self):
        if not self.active_record:
            return
        self.records.append(self.active_record)
        self.active_record = None

    def _start_record(self, task_entry: dict, user_input: str):
        self.active_record = {
            'category': task_entry.get('category', ''),
            'score_rules': list(task_entry.get('score_rules', [])),
            'task': task_entry.get('task', ''),
            'case_index': task_entry.get('case_index'),
            'task_index': task_entry.get('task_index'),
            'user_input': user_input,
            'assistant_turns': [],
        }

    def on_assistant_message(self, message: dict):
        '''Feed assistant messages back into the test agent context.'''
        if message.get('role') != 'assistant':
            return

        text = (message.get('content') or '').strip()
        tool_calls = message.get('tool_calls') or []
        if not text and tool_calls:
            tool_names = []
            for call in tool_calls:
                name = ((call.get('function') or {}).get('name') or '').strip()
                if name:
                    tool_names.append(name)
            if tool_names:
                text = f'助手正在调用工具：{", ".join(tool_names)}'

        if not text:
            return

        self.last_assistant_msg = text
        self.history.append({'role': 'assistant', 'content': text})
        if self.active_record is not None:
            self.active_record['assistant_turns'].append({
                'content': text,
                'tool_calls': message.get('tool_calls') or [],
            })

    def _generate_reply(self, prompt: str) -> str:
        ask_msgs = self.history + [{'role': 'user', 'content': prompt}]
        res = self.llm.ask(ask_msgs, stream=False)
        reply = (res.get('content') or '').strip()
        return reply or '/exit'

    def get_user_input(self) -> str:
        '''Return simulated tourist input for the current test task.'''
        self._finalize_active_record()
        current_task = self._current_task()
        if current_task is None:
            return '/exit'
        if self.show_progress:
            print(self._task_progress_text(current_task))

        if not self.initialized:
            prompt = build_prompt_from_task(current_task, self.test_spec.get('evaluation_schema', {}))
            prompt += '\n请直接以游客身份说出第一句咨询。'
            reply = self._generate_reply(prompt)
            self.initialized = True
            self.history.append({'role': 'user', 'content': reply})
            self._start_record(current_task, reply)
            self._advance_task()
            return reply

        if self.last_assistant_msg:
            prompt = (
                f'{build_prompt_from_task(current_task, self.test_spec.get("evaluation_schema", {}))}\n'
                f'导览助手刚才说：{self.last_assistant_msg}\n'
                '请继续以游客身份回复下一句。'
            )
        else:
            prompt = build_prompt_from_task(current_task, self.test_spec.get('evaluation_schema', {}))
            prompt += '\n请继续以游客身份回复下一句。'

        reply = self._generate_reply(prompt)
        self.history.append({'role': 'user', 'content': reply})
        self._start_record(current_task, reply)
        self._advance_task()
        return reply

    def finish(self):
        '''Finalize any pending record after the agent loop ends.'''
        self._finalize_active_record()

    def _dimension_max_score(self, dim_name: str) -> int:
        dims = (self.test_spec.get('evaluation_schema') or {}).get('dimensions') or {}
        dim_info = dims.get(dim_name, {})
        score_range = dim_info.get('score_range') or [0, 0]
        if isinstance(score_range, list) and len(score_range) >= 2:
            try:
                return int(score_range[1])
            except (TypeError, ValueError):
                return 0
        return 0

    def _build_evaluation_prompt(self, record: dict) -> str:
        dims = self.test_spec.get('evaluation_schema', {}).get('dimensions', {}) or {}
        dim_payload = {}
        for dim in record.get('score_rules', []):
            dim_info = dims.get(dim, {})
            dim_payload[dim] = {
                'description': dim_info.get('description', ''),
                'score_range': dim_info.get('score_range', [0, 0]),
                'criteria': dim_info.get('criteria', {}),
            }

        transcript = {
            'user_input': record.get('user_input', ''),
            'assistant_turns': record.get('assistant_turns', []),
        }

        return json.dumps({
            'task': record.get('task', ''),
            'category': record.get('category', ''),
            'score_rules': record.get('score_rules', []),
            'dimensions': dim_payload,
            'transcript': transcript,
            'scoring_requirements': {
                'return_format': {
                    'scores': '每个维度一个整数分',
                    'reasoning': '每个维度一句简短理由',
                    'overall_comment': '一句总结',
                },
                'compute_total': '按权重计算0-100总分，不要自己臆造权重',
            },
        }, ensure_ascii=False)

    def evaluate(self) -> dict:
        '''Evaluate all finished test records and return a report.'''
        self.finish()
        weights = (self.test_spec.get('evaluation_schema') or {}).get('weight') or {}
        report = {
            'summary': {
                'total_tasks': len(self.records),
                'evaluated_tasks': 0,
                'task_average_score': 0.0,
                'final_score': 0.0,
            },
            'records': [],
            'dimension_summary': {},
        }
        if not self.records:
            return report

        total_records = len(self.records)
        print(f'[Eval Progress] start 0/{total_records}', flush=True)
        task_total = 0.0
        dimension_summary: dict[str, dict[str, Any]] = {}
        for idx, record in enumerate(self.records, 1):
            print(f'[Eval Progress] {idx}/{total_records} | 类别: {record.get("category", "")}', flush=True)
            prompt = [
                {
                    'role': 'system',
                    'content': (
                        '你是一个严格的自动评测器。\n'
                        '你将根据测试任务、评分维度和对话记录，对导览助手进行打分。\n'
                        '只返回 JSON 对象，不要输出任何解释性文本。\n'
                        '输出格式必须包含 scores, weighted_total, overall_comment。'
                    ),
                },
                {
                    'role': 'user',
                    'content': self._build_evaluation_prompt(record),
                },
            ]
            try:
                raw_eval = self.evaluator_llm.ask(prompt, stream=False)
                parsed = extract_json_object(raw_eval.get('content', ''))
            except Exception as exc:
                parsed = {
                    'scores': {},
                    'overall_comment': f'评测失败：{exc}',
                }

            scores_raw = parsed.get('scores')
            scores = scores_raw if isinstance(scores_raw, dict) else {}
            reasons_raw = parsed.get('reasons')
            reasons = reasons_raw if isinstance(reasons_raw, dict) else {}
            normalized = 0.0
            score_details = {}
            for dim in record.get('score_rules', []):
                max_score = self._dimension_max_score(dim)
                weight = float(weights.get(dim, 0.0) or 0.0)
                try:
                    score = int(scores.get(dim, 0))
                except (TypeError, ValueError):
                    score = 0
                if max_score > 0:
                    score = max(0, min(score, max_score))
                    normalized += (score / max_score) * weight * 100.0
                    dim_bucket = dimension_summary.setdefault(dim, {
                        'score_sum': 0,
                        'max_sum': 0,
                        'weight': weight,
                        'task_count': 0,
                    })
                    dim_bucket['score_sum'] += score
                    dim_bucket['max_sum'] += max_score
                    dim_bucket['weight'] = weight
                    dim_bucket['task_count'] += 1
                score_details[dim] = {
                    'score': score,
                    'max_score': max_score,
                    'weight': weight,
                    'reason': reasons.get(dim, ''),
                }

            overall_total = parsed.get('weighted_total')
            if not isinstance(overall_total, (int, float)):
                overall_total = normalized

            record_report = {
                'category': record.get('category', ''),
                'task': record.get('task', ''),
                'user_input': record.get('user_input', ''),
                'assistant_turns': record.get('assistant_turns', []),
                'score_details': score_details,
                'weighted_total': round(float(overall_total), 2),
                'overall_comment': parsed.get('overall_comment', ''),
            }
            report['records'].append(record_report)
            task_total += float(overall_total)

        final_score = 0.0
        for dim, bucket in dimension_summary.items():
            score_sum = float(bucket.get('score_sum', 0) or 0)
            max_sum = float(bucket.get('max_sum', 0) or 0)
            weight = float(bucket.get('weight', 0.0) or 0.0)
            ratio = (score_sum / max_sum) if max_sum > 0 else 0.0
            bucket['ratio'] = round(ratio, 4)
            bucket['weighted_score'] = round(ratio * weight * 100.0, 2)
            final_score += ratio * weight * 100.0

        report['summary']['evaluated_tasks'] = len(report['records'])
        report['summary']['task_average_score'] = round(task_total / len(report['records']), 2)
        report['summary']['final_score'] = round(final_score, 2)
        report['dimension_summary'] = dimension_summary
        return report

    def render_report(self, report: dict) -> str:
        '''Render evaluation report as readable text.'''
        lines = []
        summary = report.get('summary', {})
        if self.categories:
            lines.append('测试范围: ' + '、'.join(self.categories))
        lines.append('自动评价结果')
        lines.append(f"总任务数: {summary.get('total_tasks', 0)}")
        lines.append(f"已评测数: {summary.get('evaluated_tasks', 0)}")
        lines.append(f"任务平均分: {summary.get('task_average_score', 0.0)}")
        lines.append(f"最终总分: {summary.get('final_score', 0.0)}")
        lines.append('')

        dim_summary = report.get('dimension_summary') or {}
        if dim_summary:
            lines.append('维度汇总')
            for dim, bucket in dim_summary.items():
                lines.append(
                    f"- {dim}: {bucket.get('score_sum', 0)}/{bucket.get('max_sum', 0)} "
                    f"(权重 {bucket.get('weight', 0.0)}) => {bucket.get('weighted_score', 0.0)}"
                )
            lines.append('')

        for idx, record in enumerate(report.get('records', []), 1):
            lines.append(f'[{idx}] {record.get("category", "")}')
            lines.append(f"任务: {record.get('task', '')}")
            lines.append(f"总分: {record.get('weighted_total', 0)}")
            for dim, detail in (record.get('score_details') or {}).items():
                lines.append(f"- {dim}: {detail.get('score', 0)}/{detail.get('max_score', 0)}")
            comment = record.get('overall_comment', '')
            if comment:
                lines.append(f"点评: {comment}")
            lines.append('')
        return '\n'.join(lines).rstrip()

    def dump_report(self, report: dict) -> Path:
        '''Persist evaluation report to logs for later review.'''
        report_path = PROJECT_ROOT / 'logs' / 'test_report.json'
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open('w', encoding='utf-8') as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        return report_path