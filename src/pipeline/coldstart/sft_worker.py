import torch

from roll.distributed.scheduler.decorator import register, Dispatch
from roll.distributed.scheduler.protocol import DataProto
from roll.utils.context_managers import state_offload_manger
from roll.utils.functionals import append_to_dict
from roll.utils.offload_states import OffloadStateType
from roll.utils.dynamic_batching import make_mini_batch_iter_for_dynamic_batching
from roll.platforms import current_platform

from roll.pipeline.sft.sft_worker import SFTWorker as BaseSFTWorker
from roll.utils.constants import IGNORE_INDEX

class SFTWorker(BaseSFTWorker):
    
    @register(Dispatch.DP_MP_DISPATCH_FIRST, clear_cache=False)
    def train_step(self, data: DataProto):
        """
        return DataProto(meta_info={'metrics': metrics})
        """
        global_step = data.meta_info.get("global_step", 0)
        is_offload_states = data.meta_info.get("is_offload_states", True)
        metrics = {}
        self.logger.info(f"{self.worker_name} generate global step {global_step}")

        with state_offload_manger(
            strategy=self.strategy,
            metrics=metrics,
            metric_infix=f"{self.cluster_name}/train_step",
            is_offload_states=is_offload_states,
            load_kwargs={"include": [OffloadStateType.model_params, OffloadStateType.other_params]},
        ):
            data = data.to(current_platform.device_type)
            data = self.strategy.get_data_input(data)
            if self.worker_config.use_dynamic_batching_in_train:
                dataloader = make_mini_batch_iter_for_dynamic_batching(
                    data = data,
                    epochs=self.pipeline_config.ppo_epochs,
                    ga_steps = self.worker_config.training_args.gradient_accumulation_steps
                )
            else:
                per_device_train_batch_size = self.worker_config.training_args.per_device_train_batch_size
                backward_batch_size = (
                    per_device_train_batch_size * self.worker_config.training_args.gradient_accumulation_steps
                )
                dataloader = data.make_iterator(
                    mini_batch_size=backward_batch_size,
                    epochs=self.pipeline_config.ppo_epochs,
                    seed=self.pipeline_config.seed,
                    dataloader_kwargs={"shuffle": True},
                )

            for batch_idx, data in enumerate(dataloader):
                data = self.build_labels(data)
                pg_metrics = self.strategy.train_step(batch=data, loss_func=self.loss_func)
                append_to_dict(metrics, pg_metrics)

            metrics["actor/lr"] = self.strategy.scheduler.get_last_lr()[0]
            data.to("cpu")

        output = DataProto(meta_info={"metrics": metrics})
        return output
    
    def build_labels(self, data: DataProto):
        response_mask = data.batch["response_mask"]
        input_ids = data.batch["input_ids"]
        response_ids = torch.where(
            response_mask.bool(), input_ids, torch.full_like(input_ids, IGNORE_INDEX)
        )
        labels = torch.cat([response_ids[..., 1:], response_ids[..., 0:1]], dim=-1)
        data.batch['labels'] = labels
        return data