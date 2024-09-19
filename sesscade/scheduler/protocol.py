from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Any, Dict, List, Literal, Optional, Union
from config.config import Config

class APIBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

class RegisterMachineRequest(APIBaseModel):
    source_url: str
    model: str
    local_name: str
    gpu_cost: Optional[int] = -1
    total_gpu_blocks: Optional[int] = -1

class GetMachineRequest(APIBaseModel):
    models_list: List[str]
    anticipate_round: Optional[float] = 1
    lowest_model: Optional[int] = 0
    virtual_kvcache: Optional[float] = 0 # the percent of the device GPU memory that is anticipated to use for caching

class AgentConfig(APIBaseModel):
    ip : float
    p: float
    tau: float

class GetMachineRequestv2(APIBaseModel):
    models_list: List[str]
    anticipate_round: Optional[float] = 1
    lowest_model: Optional[int] = 0
    agent_config: AgentConfig

class PreRequest(APIBaseModel):
    hier: List[str]