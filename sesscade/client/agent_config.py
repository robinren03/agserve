from dataclasses import dataclass, field
from typing import List

@dataclass
class AgentConfig:
    token_per_round:int = 30
    # dtype: int = 16
    round_duration:float = 3
    hier: List[str] = field(default_factory=lambda: ["llama-8b", "llama-70b", "gpt-4"])
    use_storage: bool = False
    anticipate_round = 15
    
