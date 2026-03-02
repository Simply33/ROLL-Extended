from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from roll.pipeline.agentic.agentic_config import AgenticConfig

from orchestra_config import OrchestraConfig

@dataclass
class MultiAgenticConfig(AgenticConfig):
    orchestra_args: OrchestraConfig = field(
        default=None, 
        metadata={"help": "The type of orchestra for agents."})
    
    def __post_init__(self):
        assert self.orchestra_args != None, ValueError(f"The parameter orchestra_args is necessary.")
        super().__post_init__()
