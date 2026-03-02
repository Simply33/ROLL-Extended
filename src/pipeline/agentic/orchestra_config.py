from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional
from collections import deque

from roll.utils.import_utils import safe_import_class


@dataclass
class ResponseCache:
    condition: str = field(default=None)
    team_context: str = field(default=None)

@dataclass
class AgentConfig:
    role: str = field(
        default=None,
        metadata={"help": "The role of Agent."}
    )
    parser: Optional[str] = field(
        default=None,
        metadata={"help": "The name of parser function."}
    )
    agent_system_template: str = field(
        default=None,
        metadata={"help": "The system template of current agent."}
    )
    agent_template: str = field(
        default=None,
        metadata={"help": "The user template of current agent."}
    )
    backtrack_turn: int = field(
        default=1,
        metadata={"help": "The turn number for team context backtrack."}
    )
    context: deque = field(
        default_factory=deque,
        metadata={"help": "The context deque of lm_outputs."}
    )

    def __post_init__(self):
        assert isinstance(self.agent_system_template, str), ValueError(f"The parameter agent_system_template is necessary.")
        assert isinstance(self.agent_template, str), ValueError(f"The parameter agent_template is necessary.")

    def reset_context(self):
        self.context = deque(maxlen=self.backtrack_turn)


@dataclass
class EdgeConfig:
    from_agent: str = field(
        default=None,
        metadata={"help": "The start node of edge."}
    )
    to_agent: str = field(
        default=None,
        metadata={"help": "The end node of edge."}
    )
    weight: int = field(
        default=1,
        metadata={"help": "Maximum traversable times."}
    )
    condition: str = field(
        default=None,
        metadata={"help": "The condition of edge."}
    )

    def reset_counter(self):
        self.counter = self.weight

@dataclass
class OrchestraConfig:
    start: str = field(
        default=None,
        metadata={"help": "The start node."}
    )
    terminal: str = field(
        default=None,
        metadata={"help": "The terminal node."}
    )
    nodes: List[AgentConfig] = field(
        default_factory=list,
        metadata={"help": "The list of nodes."}
    )
    edges: List[EdgeConfig] = field(
        default_factory=list,
        metadata={"help": "The list of edges."}
    )
    orchestra_cls: Optional[str] = field(
        default=None, 
        metadata={"help": "The class of the orchestra."})

    def __post_init__(self):
        assert self.start != None, ValueError(f"The start node is necessary.")
        assert self.terminal != None, ValueError(f"The terminal node is necessary.")
        
        nodes_num = len(self.nodes)
        if isinstance(self.orchestra_cls, str):
            self.orchestra_cls = safe_import_class(self.orchestra_cls)
            for nid in range(nodes_num):
                parser = getattr(self.orchestra_cls, self.nodes[nid].parser, None)
                assert callable(parser), ValueError(f"There is no callable attribute {self.nodes[nid].parser} in your orchestra_cls.")
                self.nodes[nid].parser = parser

        self.node_map = {node.role: node for node in self.nodes}
        node_map_keys = list(self.node_map.keys())
        self.edge_map = {}
        for edge in self.edges:
            from_agent = edge.from_agent
            if from_agent not in self.edge_map.keys():
                node = self.node_map.get(from_agent, None)
                assert node != None, ValueError(f"{edge.from_agent} does not exist in nodes {node_map_keys}.")
                self.edge_map[from_agent] = {
                    "node": node,
                    "edges": [edge]
                }
            else:
                self.edge_map[from_agent]['edges'].append(edge)

    def reset_edges_counter(self):
        nodes = list(self.edge_map.keys())
        for agent_role in nodes:
            edges = self.edge_map[agent_role]['edges']
            edges_num = len(edges)
            for eid in range(edges_num):
                edges[eid].reset_counter()

    def reset_nodes_context(self):
        nodes = list(self.edge_map.keys())
        for agent_role in nodes:
            node = self.edge_map[agent_role]['node']
            node.reset_context()
        

if __name__=='__main__':
    import argparse
    from dacite import from_dict
    from hydra import compose, initialize
    from omegaconf import OmegaConf
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", help="The path of the main configuration file", default="config")
    parser.add_argument(
        "--config_name", help="The name of the main configuration file (without extension).", default="sppo_config"
    )
    args = parser.parse_args()

    initialize(config_path=args.config_path, job_name="app")
    cfg = compose(config_name=args.config_name)

    cfg = cfg.orchestra_args

    orchestra_config = from_dict(data_class=OrchestraConfig, data=OmegaConf.to_container(cfg, resolve=True))
    print([getattr(x, "counter", None) for x in orchestra_config.edges])
    orchestra_config.reset_edges_counter()
    print([getattr(x, "counter", None) for x in orchestra_config.edges])
