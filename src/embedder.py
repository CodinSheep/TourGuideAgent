from FlagEmbedding import FlagModel, FlagReranker

model = FlagModel('BAAI/bge-small-en-v1.5',
                query_instruction_for_retrieval="Represent this sentence for searching relevant passages: ",
                use_fp16=True) # Setting use_fp16 to True speeds up computation with a slight performance degradation

reranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True)

import json
from config import *
import numpy as np
import os

def main():
    data_path = DATA_DIR / 'longmemeval_s_cleaned.json'
    with open(data_path, 'r') as f:
        data = json.load(f)
        
    top_k = [5]
    for k in top_k:
        succ = 0
        for test in data:
            sessions = []
            for i in range(len(test['haystack_dates'])):
                this_session = test['haystack_sessions'][i]
                this_id = test['haystack_session_ids'][i]
                emb_path = f'{DATA_DIR}/sessions_emb/{this_id}.npy'
                if not os.path.exists(emb_path):
                    combined_msg_list = []
                    for j in range(0, len(this_session), 2):
                        msg_1 = this_session[j]['content']
                        role_1 = this_session[j]['role'].upper()
                        msg_2 = this_session[j + 1]['content'] if j + 1 < len(this_session) else ''
                        role_2 = this_session[j + 1]['role'].upper() if j + 1 < len(this_session) else 'ASSISTANT'
                        combined_msg = f"{role_1}: {msg_1}\n{role_2}: {msg_2}"
                        combined_msg_list.append(combined_msg)
                    p_matrix = model.encode(combined_msg_list)
                    np.save(emb_path, p_matrix)
                else: p_matrix = np.load(emb_path)
                sessions.append({
                    'id': this_id,
                    'date': test['haystack_dates'][i],
                    'embeddings': p_matrix,
                    'raw_msg': this_session
                })

            # Recall top-k cosine similarity sessions for the question
            query = [str(test['question'])]
            q_embedding = model.encode_queries(query)

            session_scores = []
            for session in sessions:
                emb = np.atleast_2d(session['embeddings'])
                # similarity: (1, dim) @ (dim, n) -> (1, n)
                similarity_scores = (q_embedding @ emb.T).flatten()
                # session-level score: take the maximum similarity over the session's messages
                best_idx = int(np.argmax(similarity_scores))
                best_score = float(similarity_scores[best_idx])
                session_scores.append({
                    'id': session['id'],
                    'date': session['date'],
                    'score': best_score,
                    'best_idx': best_idx,
                    'similarity_scores': similarity_scores,
                    'raw_msg': session['raw_msg']
                })

            top_sessions = sorted(session_scores, key=lambda x: x['score'], reverse=True)[:k]
            # 检查top_sessions中任何一个session的raw_msg列表中是否有包含键值'has_answer',如果有则认为成功
            if any(any('has_answer' in msg for msg in s['raw_msg']) for s in top_sessions):
                succ += 1

        print(f"Top-{k} retrieval success rate: {succ}/{len(data)} ({succ / len(data):.2%})")


    # # 初始化重排序模型
    # reranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True)

    # # 基于召回的 top-10 构造候选内容（每个会话取最相关的一组 user/assistant）
    # rerank_candidates = []
    # for s in top_sessions:
    #     msg_idx = s['best_idx'] * 2
    #     role_1 = s['raw_msg'][msg_idx]['role'].upper() if msg_idx < len(s['raw_msg']) else 'USER'
    #     text_1 = str(s['raw_msg'][msg_idx]['content']) if msg_idx < len(s['raw_msg']) else ''
    #     role_2 = s['raw_msg'][msg_idx + 1]['role'].upper() if msg_idx + 1 < len(s['raw_msg']) else 'ASSISTANT'
    #     text_2 = str(s['raw_msg'][msg_idx + 1]['content']) if msg_idx + 1 < len(s['raw_msg']) else ''
    #     passage = f"{role_1}: {text_1}\n{role_2}: {text_2}"
    #     rerank_candidates.append({
    #         'id': s['id'],
    #         'date': s['date'],
    #         'retrieval_score': s['score'],
    #         'passage': passage
    #     })

    # # 计算重排序分数
    # sentence_pairs: list[tuple[str, str]] = [(query[0], str(c['passage'])) for c in rerank_candidates]
    # try:
    #     rerank_raw_scores = reranker.compute_score(sentence_pairs, normalize=True)
    #     if rerank_raw_scores is None:
    #         rerank_scores = [0.0 for _ in rerank_candidates]
    #     else:
    #         rerank_scores = np.atleast_1d(rerank_raw_scores).astype(float).tolist()
    # except AttributeError as e:
    #     # Fallback when reranker dependencies are incompatible (e.g. transformers major mismatch)
    #     if 'prepare_for_model' in str(e):
    #         print('\n[Warn] Reranker skipped due to dependency mismatch. Falling back to retrieval score order.')
    #         rerank_scores = [float(c['retrieval_score']) for c in rerank_candidates]
    #     else:
    #         raise

    # for c, score in zip(rerank_candidates, rerank_scores):
    #     c['rerank_score'] = float(score)

    # # 按重排序分数重新排序
    # reranked_top_sessions = sorted(rerank_candidates, key=lambda x: x['rerank_score'], reverse=True)

    # print('\nTop-10 sessions after rerank:')
    # for rank, c in enumerate(reranked_top_sessions, start=1):
    #     passage_preview = str(c['passage'])[:300].replace('\n', ' ')
    #     print(
    #         f"#{rank}: session_id={c['id']} date={c['date']} "
    #         f"rerank_score={c['rerank_score']:.4f} retrieval_score={c['retrieval_score']:.4f}"
    #     )
    #     print(f"  Passage: {passage_preview}")

if __name__ == '__main__':
    main()
        
