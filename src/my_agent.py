import sys
from pathlib import Path
_src_dir = Path(__file__).resolve().parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from llm import LLM
from logger import logger
from typing import Generator, Optional, Literal, Callable, Any
import json
import re
import heapq
from datetime import datetime
from memory import Memory
from config import *
import requests
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

class ToolHandler:
    def __init__(self, tool_schema: list[dict], tool_funcs: dict[str, Callable] | None = None):
        self.tool_schema = tool_schema
        self.tool_map = {}
        tool_funcs = tool_funcs or {}

        for tool in tool_schema:
            name = tool["function"]["name"]
            if name in tool_funcs:
                self.tool_map[name] = tool_funcs[name]
            elif hasattr(self, name):
                self.tool_map[name] = getattr(self, name)
            else:
                self.tool_map[name] = self.undefined_tool

        # Museum relevant configuration
        self.CMA_API_URL = "https://openaccess-api.clevelandart.org/api/artworks/"
        with open(MEM_DIR / 'rooms_detected.json', 'r', encoding='utf-8') as f:
            self.rooms = json.load(f)
        self.room_centers = {
            str(room['id']): tuple(room['center'])
            for room in self.rooms
            if room.get('id') and room.get('center') and len(room['center']) >= 2
        }
        self.VISIBLE_GALLERIES = set([r['id'] for r in self.rooms])
        self.SELECT_FIELDS = ",".join(["id", "title", "creators", "culture", "creation_date", "type", "tombstone", "wall_description", "url", "images"])
        
        # Museum map
        self.grid_map = MEM_DIR / 'grid_map.png'
        self.true_map = MEM_DIR / 'true_map.png'
        self.path_output = MEM_DIR / 'search_path_result.png'
        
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
    
    def _request_cma(self, gallery: str, q: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        gallery = gallery.strip().lower()

        params = {
            "gallery": gallery,
            "limit": limit,
            "indent": 2,
            "fields": self.SELECT_FIELDS,
        }

        if q:
            params["q"] = q.strip()

        response = requests.get(self.CMA_API_URL, params=params, timeout=5)
        response.raise_for_status()

        data = response.json().get("data", [])

        # CMA API 不返回 gallery，需要手动补回去
        for item in data:
            item["gallery"] = gallery

        return data

    def _clean_artwork(self, item: dict[str, Any]) -> dict[str, Any]:
        creators = item.get("creators") or []
        creator_names = []

        for creator in creators:
            name = creator.get("description") or creator.get("name")
            if name:
                creator_names.append(name)

        images = item.get("images") or {}
        image_url = None

        if isinstance(images, dict):
            web = images.get("web")
            if isinstance(web, dict):
                image_url = web.get("url")

        description = (
            item.get("wall_description")
            or item.get("tombstone")
            or ""
        )

        return {
            "id": item.get("id"),
            "title": item.get("title"),
            "creator": "; ".join(creator_names) if creator_names else None,
            "culture": item.get("culture"),
            "date": item.get("creation_date"),
            "type": item.get("type"),
            "description": self._shorten_text(description, max_len=600),
            "gallery": item.get("gallery"),
            "url": item.get("url"),
            "image_url": image_url,
        }

    def _shorten_text(self, text: str | None, max_len: int = 600) -> str | None:
        if not text:
            return None
        text = " ".join(text.split())
        if len(text) <= max_len:
            return text
        return text[:max_len].rstrip() + "..."
    
    def search_cma_artworks(self, gallery: str | None = None, q: str | None = None) -> str:
        """
        Search artworks only within visible second-floor galleries.
        Return at most 5 cleaned results to the LLM.
        """

        if not gallery and not q:
            raise ValueError("At least one of 'gallery' or 'q' must be provided.")

        if gallery:
            gallery = gallery.strip()
            if gallery not in self.VISIBLE_GALLERIES:
                return json.dumps([{
                    "error": "gallery_not_visible",
                    "message": f"Gallery {gallery} is not visible in the current museum guide scope."
                }])

        # Case 1: gallery + optional q
        if gallery:
            results = self._request_cma(gallery=gallery, q=q, limit=6)
            return json.dumps([self._clean_artwork(item) for item in results[:6]], ensure_ascii=False)

        # Case 2: q only
        # Important: do NOT search the whole museum.
        # Search only inside visible galleries.
        collected = []
        seen_ids = set()

        for visible_gallery in self.VISIBLE_GALLERIES:
            results = self._request_cma(gallery=visible_gallery, q=q, limit=2)
            for item in results:
                artwork_id = item.get("id")
                if artwork_id in seen_ids:
                    continue
                seen_ids.add(artwork_id)
                collected.append(self._clean_artwork(item))
                if len(collected) >= 6:
                    return json.dumps(collected, ensure_ascii=False)
        return json.dumps(collected, ensure_ascii=False)
    
    def read_sop_doc(self, id: int):
        doc_path = MEM_DIR / 'sop' / f'{id}.md'
        if not doc_path.exists():
            return f'The requested SOP document with id {id} does not exist.'
        with open(doc_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return content
    
    def _load_grid(self, image_path: Path, threshold: int = 200):
        img = Image.open(image_path).convert('L')
        gray = np.array(img)
        grid = (gray < threshold).astype(int)
        return grid, gray

    def _heuristic(self, a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _is_in_bounds(self, grid: np.ndarray, point: tuple[int, int]) -> bool:
        x, y = point
        rows, cols = grid.shape
        return 0 <= x < cols and 0 <= y < rows

    def _clamp_to_bounds(self, grid: np.ndarray, point: tuple[int, int]) -> tuple[int, int]:
        x, y = point
        rows, cols = grid.shape
        return (min(max(x, 0), cols - 1), min(max(y, 0), rows - 1))

    def _find_nearest_free_cell(self, grid: np.ndarray, point: tuple[int, int]) -> tuple[int, int] | None:
        if not self._is_in_bounds(grid, point):
            return None

        if grid[point[1]][point[0]] == 1:
            return point

        rows, cols = grid.shape
        queue = [point]
        visited = {point}

        for x, y in queue:
            for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                nx, ny = x + dx, y + dy
                nxt = (nx, ny)
                if nxt in visited:
                    continue
                if not (0 <= nx < cols and 0 <= ny < rows):
                    continue
                if grid[ny][nx] == 1:
                    return nxt
                visited.add(nxt)
                queue.append(nxt)

        return None

    def _astar(self, grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]):
        rows, cols = grid.shape
        open_set = []
        heapq.heappush(open_set, (0, start))

        came_from = {}
        g_score = {start: 0}
        visited = set()

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                return path[::-1]

            visited.add(current)
            x, y = current

            for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < cols and 0 <= ny < rows):
                    continue
                if grid[ny][nx] == 0:
                    continue

                neighbor = (nx, ny)
                tentative_g = g_score[current] + 1

                if neighbor in visited:
                    continue

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + self._heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score, neighbor))

        return None

    def _visualize_path(self, map_path, path: list[tuple[int, int]], start: tuple[int, int], goal: tuple[int, int]):
        true_img = np.array(Image.open(map_path))
        plt.figure(figsize=(12, 12))
        plt.imshow(true_img, origin='upper')

        if path:
            xs = [p[0] for p in path]
            ys = [p[1] for p in path]
            plt.plot(xs, ys, color='red', linewidth=2.0)

        plt.scatter(start[0], start[1], color='lime', s=40, label='start')
        plt.scatter(goal[0], goal[1], color='yellow', s=40, label='goal')
        plt.title('A* Path Planning')
        plt.savefig(self.path_output, dpi=200, bbox_inches='tight')
        plt.close()

    def search_path(self, start: str, end: str):
        if start not in self.room_centers:
            return f'Unknown start gallery id: {start}'
        if end not in self.room_centers:
            return f'Unknown end gallery id: {end}'

        grid, _ = self._load_grid(self.grid_map)

        start_center = self.room_centers[start]
        end_center = self.room_centers[end]
        start_point = (int(round(start_center[0])), int(round(start_center[1])))
        end_point = (int(round(end_center[0])), int(round(end_center[1])))

        start_point = self._clamp_to_bounds(grid, start_point)
        end_point = self._clamp_to_bounds(grid, end_point)

        start_free = self._find_nearest_free_cell(grid, start_point)
        end_free = self._find_nearest_free_cell(grid, end_point)

        if start_free is None:
            return f'Could not find a free cell near start id {start}'
        if end_free is None:
            return f'Could not find a free cell near end id {end}'

        path = self._astar(grid, start_free, end_free)
        if path is None:
            return f'No path found between {start} and {end}'

        self._visualize_path(self.true_map, path, start_free, end_free)
        logger.info(f'Path saved to {self.path_output}')
        return f'From {start} to {end}, path length: {len(path)}. Already visualized.'

    def undefined_tool(self, **kwargs) -> str:
        '''Fallback for undefined tools.'''
        return '工具未定义。'

class ToolAgent():
    ''''An agent that can use tools.'''
    def __init__(self, llm: LLM, system_prompt: str, handler: ToolHandler, memory: Memory, max_turns = 100, max_retries = 2):
        self.llm = llm
        self.memory = memory
        self.tokens = 0
        self.cur_turn = 0
        self.system_prompt = system_prompt
        self.handler = handler
        self.max_turns = max_turns
        self.max_retries = max_retries
        self.valid_tools = []
        self.state: Literal['executing', 'done', 'error'] = 'done'
        
    def run(self):
        '''Run the agent loop.'''
        self.memory.add({'role': 'system', 'content': self.assemble_sys_prompt()})
        while(self.cur_turn < self.max_turns and self.state != 'error'):
            self.memory.auto_compact()
            logger.info(f'=== Turn {self.cur_turn} ===')
            cur_input = self.get_user_input()
            if cur_input == '/exit':
                break
            elif cur_input == '/memory':
                logger.debug('\n== Current Work Memory ==\n%s', self.memory.readable_format(self.memory.raw_msg))
                continue
            date = datetime.now().strftime('%Y/%m/%d (%a) %H:%M')
            self.memory.add({'role': 'user', 'content': date + '\n' + cur_input})
            self.memory.auto_dream()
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
                self.memory.add(res)
                tool_calls = res.get('tool_calls') or []
                if tool_calls:
                    tool_results = self.handler.execute_tool(tool_calls)
                    for tool_res in tool_results:
                        self.memory.add(tool_res)
                else:
                    self.state = 'done'
            self.cur_turn += 1
        if self.state == 'error':
            logger.error('Agent stopped due to error.')
            
    def process_message(self, user_input: str):
        """Process a single user message and yield structured events for SSE streaming.

        Yields dicts with 'type' and 'data' keys.
        Event types: token, tool_call, tool_result, done, error.
        """
        if self.cur_turn >= self.max_turns:
            yield {'type': 'error', 'data': 'Maximum number of turns reached.'}
            return

        self.memory.auto_compact()
        date = datetime.now().strftime('%Y/%m/%d (%a) %H:%M')
        self.memory.add({'role': 'user', 'content': date + '\n' + user_input})
        self.memory.auto_dream()
        self.state = 'executing'
        self.update_valid_tools()

        full_content = ''   # accumulated raw content across all chat rounds
        emitted_len = 0     # how many clean chars already emitted

        while self.state != 'done':
            gen = self.chat()
            res = None
            while True:
                try:
                    chunk = next(gen)
                    if chunk:
                        full_content += chunk
                        # Strip <summary>…</summary> from the stream so the
                        # frontend never sees internal memory-compaction markup.
                        clean = re.sub(
                            r'<summary>[\s\S]*?</summary>',
                            '',
                            full_content,
                            flags=re.IGNORECASE,
                        )
                        new_part = clean[emitted_len:]
                        if new_part:
                            yield {'type': 'token', 'data': new_part}
                        emitted_len = len(clean)
                except StopIteration as e:
                    res = e.value
                    break

            if not isinstance(res, dict):
                yield {'type': 'error', 'data': 'LLM did not return a valid assistant message dict.'}
                self.state = 'error'
                return

            self.memory.add(res)
            tool_calls = res.get('tool_calls') or []
            if tool_calls:
                for tc in tool_calls:
                    func = tc.get('function', {})
                    yield {
                        'type': 'tool_call',
                        'data': {
                            'name': func.get('name'),
                            'arguments': func.get('arguments'),
                            'id': tc.get('id'),
                        }
                    }
                tool_results = self.handler.execute_tool(tool_calls)
                for tr in tool_results:
                    tc_id = tr.get('tool_call_id')
                    tc_name = next(
                        (tc.get('function', {}).get('name')
                         for tc in tool_calls if tc.get('id') == tc_id),
                        'unknown'
                    )
                    yield {
                        'type': 'tool_result',
                        'data': {
                            'name': tc_name,
                            'tool_call_id': tc_id,
                            'content': tr.get('content', ''),
                        }
                    }
                    self.memory.add(tr)
            else:
                self.state = 'done'
                # Also strip summary from the final content sent in the done event.
                final_clean = re.sub(
                    r'<summary>[\s\S]*?</summary>',
                    '',
                    full_content,
                    flags=re.IGNORECASE,
                )
                yield {'type': 'done', 'data': final_clean}

        self.cur_turn += 1

    def chat(self) -> Generator[str, None, dict | None]:
        '''Multi-turn chat given a user input.'''
        turn_tokens = 0
        gen: dict | None = None
        for attempt in range(self.max_retries + 1):
            gen = yield from self.llm.ask(self.memory.raw_msg, self.valid_tools, temperature=0.7)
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
        self.memory.cur_context_length = turn_tokens if turn_tokens > 0 else self.memory.cur_context_length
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
        return self.system_prompt + '\n\n' + self.memory.user_profile
    
def create_agent() -> ToolAgent:
    """Create and configure a ToolAgent for the museum tour guide."""
    system_prompt_path = ASSETS_DIR / 'system_prompt.md'
    with open(system_prompt_path, 'r', encoding='utf-8') as f:
        system_prompt = f.read()
    layout_path = MEM_DIR / 'layout.md'
    with open(layout_path, 'r', encoding='utf-8') as f:
        layout = f.read()
        system_prompt += '\n\n' + layout
    sop_list_path = MEM_DIR / 'sop_list.md'
    with open(sop_list_path, 'r', encoding='utf-8') as f:
        sop_list = f.read()
        system_prompt += '\n\n' + sop_list
    tool_schema_path = MEM_DIR / 'tool_schema.json'
    with open(tool_schema_path, 'r', encoding='utf-8') as f:
        tool_schema = json.load(f)

    memory = Memory(max_context_length=10_000)
    handler = ToolHandler(tool_schema, {'recall': memory.recall, 'read_session': memory.read_session})
    agent_loop_llm = LLM(LLM_CONFIG['deepseek'], model='deepseek-chat')
    return ToolAgent(agent_loop_llm, system_prompt, handler, memory, max_turns=100)


def main():
    agent = create_agent()
    agent.run()

if __name__ == "__main__":
    main()