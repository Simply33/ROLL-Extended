from dataclasses import dataclass

from roll.pipeline.agentic.agentic_config import AgenticConfig
from roll.utils.import_utils import safe_import_class

@dataclass
class AgenticColdStartConfig(AgenticConfig):

    def __post_init__(self):
        self.reference.model_args.model_name_or_path = self.actor_infer.model_args.model_name_or_path

        super().__post_init__()
        
        self.pretrain = self.actor_infer.model_args.model_name_or_path
        self.train_env_manager.model_args.model_name_or_path = self.actor_infer.model_args.model_name_or_path
        self.val_env_manager.model_args.model_name_or_path = self.actor_infer.model_args.model_name_or_path
        self.actor_train.worker_cls = "src.pipeline.agentic_coldstart.SFTWorker"

        self.actor_infer.strategy_args.strategy_config["logits_processors"] = [
            safe_import_class(
                self.actor_infer.strategy_args.strategy_config.get("logits_processors", "")
            )
        ]


