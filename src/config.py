from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / 'assets'
MEM_DIR = PROJECT_ROOT / 'mem'
DATA_DIR = PROJECT_ROOT / 'data'

LLM_CONFIG = json.loads((ASSETS_DIR / 'llm_config.json').read_text(encoding='utf-8'))

CC0_URL = "https://openaccess-api.clevelandart.org/api/artworks/" 