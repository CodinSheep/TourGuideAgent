from memory import WorkMemory
from llm import LLM
from config import *
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed


DEFAULT_MAX_WORKERS = 10


def _save_summary_atomic(summary_path, cur_summary):
    tmp_path = summary_path.with_suffix(summary_path.suffix + '.tmp')
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(cur_summary, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, summary_path)


def _build_user_msg(session):
    user_msg = '# Conversation History\n'
    for msg in session:
        user_msg += f"== {msg['role'].upper()} ==\n{msg['content']}\n\n"
    return user_msg


def _summarize_one_session(s_id, session, prompt):
    work_llm = LLM(config=LLM_CONFIG['deepseek'], model='deepseek-chat')
    work_mem = WorkMemory(llm=work_llm)
    work_mem.prompt = prompt
    work_mem.clear()
    work_mem.add({'role': 'system', 'content': work_mem.prompt})
    work_mem.add({'role': 'user', 'content': _build_user_msg(session)})
    res = work_mem.llm.ask(work_mem.raw_msg, stream=False, temperature=0.0)
    usage = work_mem.llm.last_usage
    prompt_tokens = getattr(usage, 'prompt_tokens', None)
    completion_tokens = getattr(usage, 'completion_tokens', None)
    return {
        'id': s_id,
        'summary': res.get('content', ''),
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
    }

def main():
    data_path = DATA_DIR / 'preference_test.json'
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    summary_path = DATA_DIR / 'sessions_summary.json'
    if summary_path.exists():
        with open(summary_path, 'r', encoding='utf-8') as f:
            cur_summary = json.load(f)
    else:
        cur_summary = []

    prompt = '''
        You are a helpful assistant for summarizing long conversation sessions.
        You need to extract a structured summary containing user profile and key information like:
        ------- Example -------
        # User Profile
        1. Name: xxx, Age: xxx
        2. Prefer A, B, C, ……
        # Key Events
        1. Theme [……],  User did xxx, Assistant did xxx.
        2. ……
        -----------------------
        You **MUST** complete the summary as concisely as possible.
    '''

    summarized_sessions = {s['id'] for s in cur_summary if 'id' in s}
    tasks = []
    for test in data:
        for s_id, session in zip(test['haystack_session_ids'], test['haystack_sessions']):
            if s_id in summarized_sessions:
                continue
            tasks.append((s_id, session))
            summarized_sessions.add(s_id)

    if not tasks:
        print('No pending sessions to summarize.')
        return

    max_workers = int(os.getenv('SUMMARY_MAX_WORKERS', DEFAULT_MAX_WORKERS))
    max_workers = max(1, min(max_workers, len(tasks)))
    print(f'Pending sessions: {len(tasks)}; workers: {max_workers}')

    completed = 0
    failed = 0
    _save_summary_atomic(summary_path, cur_summary)

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_session = {
                executor.submit(_summarize_one_session, s_id, session, prompt): s_id
                for s_id, session in tasks
            }

            for future in as_completed(future_to_session):
                s_id = future_to_session[future]
                try:
                    result = future.result()
                except Exception as e:
                    failed += 1
                    print(f'Failed {s_id}: {e}')
                    continue

                completed += 1
                cur_summary.append(result)
                _save_summary_atomic(summary_path, cur_summary)
                print(
                    f"Done {s_id} ({completed}/{len(tasks)}), tokens: "
                    f"{result['prompt_tokens']}/{result['completion_tokens']}"
                )
    finally:
        # Best-effort final checkpoint so in-memory completed results are not lost on unexpected errors.
        _save_summary_atomic(summary_path, cur_summary)

    print(f'Finished. completed={completed}, failed={failed}, total={len(tasks)}')

if __name__ == '__main__':
    main()