"""
Hydra + Pydantic configuration models
"""

from pydantic import BaseModel, Field, ValidationError, TypeAdapter
from typing import Optional, List, Any, Dict, Annotated, Union
from pathlib import Path
from omegaconf import OmegaConf, DictConfig, ListConfig
import os
from datetime import datetime


# =====================================================
# OmegaConf Resolvers
# =====================================================

def register_omegaconf_resolvers():
    
    OmegaConf.register_new_resolver("env", lambda var, default=None: os.getenv(var, default), replace=True)
    OmegaConf.register_new_resolver("fname", lambda text: str(text).split('/')[-1], replace=True)
    OmegaConf.register_new_resolver("slugify", lambda text: text.replace('/', '-').replace('_', '-').lower().replace(' ', '-'), replace=True)
    OmegaConf.register_new_resolver("upper", lambda text: str(text).upper(), replace=True)
    OmegaConf.register_new_resolver("lower", lambda text: str(text).lower(), replace=True)
    OmegaConf.register_new_resolver("timestamp", lambda fmt="%Y%m%d_%H%M": datetime.now().strftime(fmt), replace=True)
    
    # Arithmetic
    OmegaConf.register_new_resolver("add", lambda a, b: a + b, replace=True)
    OmegaConf.register_new_resolver("sub", lambda a, b: a - b, replace=True)
    OmegaConf.register_new_resolver("mul", lambda a, b: a * b, replace=True)
    OmegaConf.register_new_resolver("div", lambda a, b: a / b, replace=True)
    OmegaConf.register_new_resolver("idiv", lambda a, b: a // b, replace=True)

    # Path
    OmegaConf.register_new_resolver("basename", lambda p: os.path.basename(p), replace=True)

    # String/List
    OmegaConf.register_new_resolver("rmspace", lambda s, sub: str(s).replace(" ", sub), replace=True)
    OmegaConf.register_new_resolver("join", lambda x, sep: join_list(x, sep), replace=True)

    # Other
    OmegaConf.register_new_resolver("tuple2", lambda s: [float(s), float(s)], replace=True)
    OmegaConf.register_new_resolver("gt0", lambda s: s > 0, replace=True)
    OmegaConf.register_new_resolver("cmaxgt0", lambda s: C_max(s) > 0, replace=True)
    OmegaConf.register_new_resolver("not", lambda s: not s, replace=True)
    OmegaConf.register_new_resolver("cmaxgt0orcmaxgt0", lambda a, b: C_max(a) > 0 or C_max(b) > 0, replace=True)
    OmegaConf.register_new_resolver("slash_slice", lambda p, s, e=None: "/".join([x for x in str(p).replace('\\', '/').split('/') if x][s:e]), replace=True)

# ======================================================= #
def config_to_primitive(config, resolve: bool = True) -> Any:
    return OmegaConf.to_container(config, resolve=resolve)

def C_max(value: Any) -> float:
    if isinstance(value, (int, float)):
        return value
    else:
        value = config_to_primitive(value)
        if not isinstance(value, list):
            raise TypeError(f"Scalar specification only supports list, got {type(value)}")
        if len(value) >= 6:
            max_value = value[2]
            for i in range(4, len(value), 2):
                max_value = max(max_value, value[i])
            value = [value[0], value[1], max_value, value[3]]
        if len(value) == 3:
            value = [0] + value
        assert len(value) == 4, f"Invalid scalar specification: {value}"
        start_step, start_value, end_value, end_step = value
        return max(start_value, end_value)

def join_list(cfg_list: list, sep: str = "_") -> str:
    return sep.join(str(x) for x in cfg_list)


register_omegaconf_resolvers()


# =====================================================
# Pydantic Configuration Models
# =====================================================


# def parse_comma_separated_string(v):
#     if v is None:
#         return None
#     if isinstance(v, str):
#         return [param.strip() for param in v.split(',') if param.strip()]
#     return v

def parse_path_string(v):
    if isinstance(v, str):
        return Path(v)
    return v


        




