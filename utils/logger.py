import os
import sys
import logging
import importlib.util
from pathlib import Path
from datetime import datetime

# Helper to delay import and check for accelerate
_accelerate_spec = importlib.util.find_spec("accelerate")
_ACCELERATE_AVAILABLE = _accelerate_spec is not None

if _ACCELERATE_AVAILABLE:
    from accelerate.state import AcceleratorState

import torch.distributed as dist

# ==============================================================
# Distributed Manager
# ==============================================================
class _DistributedManager:
    """
    A singleton class to manage distributed environment information.
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        self.use_accelerate = False
        self.rank = 0
        self.is_main_process = True

        # 1. Prioritize Accelerate
        if _ACCELERATE_AVAILABLE and os.environ.get("ACCELERATE_PROCESS_ID"):
            try:
                state = AcceleratorState()
                self.rank = state.process_index
                self.is_main_process = state.is_main_process
                self.use_accelerate = True
                return
            except Exception:
                pass

        # 2. Fallback to torch.distributed
        try:
            if dist.is_available() and dist.is_initialized():
                self.rank = dist.get_rank()
                self.is_main_process = self.rank == 0
                return
        except Exception:
            pass
            
        # 3. Fallback to environment variables
        rank_keys = ("RANK", "LOCAL_RANK", "SLURM_PROCID", "JSM_NAMESPACE_RANK")
        for key in rank_keys:
            rank_str = os.environ.get(key)
            if rank_str is not None:
                self.rank = int(rank_str)
                self.is_main_process = self.rank == 0
                return

# Initialize the singleton
distributed_manager = _DistributedManager()


def get_rank():
    return distributed_manager.rank

    
def is_master():
    return distributed_manager.is_main_process


logs = set()

# ==============================================================
# Formatters and Handlers
# ==============================================================
class ColoredFilter(logging.Filter):
    RESET = "\033[0m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"

    COLORS = {
        "WARNING": YELLOW,
        "WARN": YELLOW,
        "INFO": GREEN,
        "DEBUG": BLUE,
        "CRITICAL": MAGENTA,
        "ERROR": RED,
    }

    def __init__(self):
        super().__init__()

    def filter(self, record):
        if record.levelname in self.COLORS:
            color_start = self.COLORS[record.levelname]
            record.levelname = f"{color_start}[{record.levelname}]{self.RESET}"
            record.msg = f"{color_start}{record.msg}{self.RESET}"
        return True
    
class ColoredFormatter(logging.Formatter):
    COLORS = {
        "WARNING": "\033[33m",
        "WARN": "\033[33m",
        "INFO": "\033[32m",
        "DEBUG": "\033[34m",
        "CRITICAL": "\033[35m",
        "ERROR": "\033[31m",
    }
    RESET = "\033[0m"

    def format(self, record):
        color = self.COLORS.get(record.levelname, "")
        message = super().format(record)
        return f"{color}{message}{self.RESET}"


def _configure_logger(logger, level, path=None, log_all_ranks=False):
    """Internal helper to configure a logger with handlers."""
    logger.setLevel(level)
    logger.propagate = False  # CRITICAL: Prevent Hydra/Root logger from duplicating logs
    logger.handlers.clear()   # Remove existing handlers (including Accelerate's or Hydra's)

    # Formatters
    format_str = f'[%(levelname)s-%(asctime)s-rank{get_rank()}-%(filename)s#%(lineno)d]: %(message)s'
    formatter = logging.Formatter(format_str)
    color_formatter = ColoredFormatter(format_str)

    # 1. Console Handler
    # If log_all_ranks is True, all processes get a handler.
    # Otherwise, only the main process gets a handler and others get a NullHandler.
    if log_all_ranks or is_master():
        console_handler = logging.StreamHandler(stream=sys.stderr)
        console_handler.setLevel(level)
        console_handler.setFormatter(color_formatter)
        logger.addHandler(console_handler)
    else:
        # Non-master processes get a NullHandler to prevent "No handlers could be found" warning
        logger.addHandler(logging.NullHandler())

    # 2. File Handler (Optional)
    if path is not None:
        # Ensure directory exists (only master needs to do this usually, but for safety)
        if is_master():
            path_p = Path(path) / datetime.now().strftime("%Y%m%d_%H%M")
            path_p.mkdir(parents=True, exist_ok=True)
            
            # Each rank writes to its own file if needed, or just master
            # Here we follow the original logic: usually only master logs to file, 
            # or we can let every rank log to a separate file.
            # Assuming we want separate logs per rank if path is provided:
            file_handler = logging.FileHandler(path_p / f'rank{get_rank()}.log', mode='w')
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

# ==============================================================
# Exception Catcher
# ==============================================================
import functools
class _LogCatcher:
    """
    Helper class to implement loguru-like @logger.catch functionality
    attached to standard logging instances.
    """
    def __init__(self, logger, reraise=True):
        self.logger = logger
        self.reraise = reraise

    def __call__(self, func=None, *, reraise=None):
        if func is None:
            return functools.partial(self.__call__, reraise=reraise)

        if reraise is None:
            reraise = self.reraise

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception:
                exc_type, exc_value, exc_tb = sys.exc_info()
                msg_parts = [f"\n❌ [CRITICAL ERROR] Function '{func.__name__}' failed!"]
                msg_parts.append(f"Exception: {exc_type.__name__}: {exc_value}\n")
                msg_parts.append("--- Local Variables in Stack Trace ---")

                tb = exc_tb
                while tb:
                    frame = tb.tb_frame
                    code = frame.f_code
                    msg_parts.append(f"\n📂 File: {code.co_filename}, Line: {tb.tb_lineno}, In: {code.co_name}")
                    
                    local_vars = frame.f_locals
                    if local_vars:
                        for name, value in local_vars.items():
                            if not name.startswith("__"):
                                try:
                                    val_str = str(value)
                                    if hasattr(value, "shape"):
                                        val_str = f"<{type(value).__name__} shape={value.shape}>"
                                    elif len(val_str) > 200:
                                        val_str = val_str[:200] + "..."
                                    msg_parts.append(f"   ➤ {name} = {val_str}")
                                except:
                                    msg_parts.append(f"   ➤ {name} = <Error printing value>")
                    tb = tb.tb_next
                
                msg_parts.append("\n--------------------------------------\n")
                full_msg = "\n".join(msg_parts)

                self.logger.error(full_msg)

                if reraise:
                    raise
        return wrapper

# ==============================================================
# Loggers (exposed externally)
# ==============================================================
def init_log(name, level=logging.INFO):
    """
    Initializes a logger.
    We bypass accelerate.logging.get_logger to have full control over handlers and propagation.
    """
    if (name, level) in logs:
        return logging.getLogger(name)

    logs.add((name, level))
    logger = logging.getLogger(name)
    
    # Initial configuration
    _configure_logger(logger, level)
    logger.catch = _LogCatcher(logger)
    
    return logger


def set_log(logger_to_override, level=logging.DEBUG, path=None, log_all_ranks=False):
    """
    Re-configures an existing logger.
    """
    _configure_logger(logger_to_override, level, path, log_all_ranks=log_all_ranks)


def set_all_log(level=logging.DEBUG, path=None, log_all_ranks=False):
    """
    Configures all existing loggers.
    """
    # Configure root logger
    _configure_logger(logging.getLogger(), level, path, log_all_ranks=log_all_ranks)
    
    for name in logging.root.manager.loggerDict:
        logger = logging.getLogger(name)
        _configure_logger(logger, level, path)