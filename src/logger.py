"""日志配置模块 - 将输出同时记录到文件和控制台"""

import logging
from pathlib import Path
from datetime import datetime
from .config import PROJECT_ROOT

def setup_logger(name: str = 'agent_pj', log_dir: str = "") -> logging.Logger:
    """ A logger system """
    # 确定日志目录
    if log_dir == "":
        # 获取项目根目录（src 目录的上一级）
        project_root = PROJECT_ROOT
        log_dir = str(project_root / 'logs')
    
    # 创建日志目录
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    # 日志文件路径（按日期命名）
    log_file = str(Path(log_dir) / f'agent_{datetime.now().strftime("%Y%m%d")}.log')
    
    # 创建 logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    # 防止重复处理器
    if logger.hasHandlers():
        logger.handlers.clear()
    
    # 日志格式
    formatter = logging.Formatter(
        fmt='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 文件处理器（记录所有信息到文件）
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # 控制台处理器（同步显示）
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger

logger = setup_logger()
