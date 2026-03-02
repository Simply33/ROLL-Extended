from typing import List
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch
from tensordict import TensorDict

from roll.pipeline.agentic.env_manager.base_env_manager import RolloutCache
from roll.pipeline.agentic.env_manager.token_mask_utils import custom_apply_chat_template
from roll.distributed.scheduler.protocol import DataProto
from roll.pipeline.agentic.env_manager.traj_env_manager import TrajEnvManager
from roll.utils.functionals import pad_to_length, aggregate_metrics
from roll.utils.hash_utils import compute_object_hash
from roll.utils.str_utils import contains_renderable_field
from roll.utils.constants import GenerateStopReason

from src.pipeline.agentic.orchestra_config import ResponseCache


class MultiAgentEnvManager(TrajEnvManager):
    """
    多智能体环境管理器
    支持多个策略模型协作完成任务
    """

    team_context_template: str = """
    <{role}>
    Your teammate {role} output: {response}
    </{role}>

    """

    def _make_decision(self, rollout_cache: RolloutCache, role: str):
        lm_input = self.format_messages(rollout_cache, role)
        input_ids = lm_input.batch["input_ids"]

        if input_ids.shape[1] >= self.pipeline_config.sequence_length:
            self.logger.warning(f"sequence_length = {self.pipeline_config.sequence_length} input_ids length = {input_ids.shape[1]},"
                                f"maybe you should increase the response_length")
            return DataProto(meta_info={"stop_reason": GenerateStopReason.MAX_LENGTH})

        max_new_tokens = min(self.env_config["max_tokens_per_step"],
                             self.worker_config.generating_args.max_new_tokens,
                             self.pipeline_config.sequence_length-input_ids.shape[1])
        generation_config = self.worker_config.generating_args.to_dict()
        generation_config["max_new_tokens"] = min(max_new_tokens, self.pipeline_config.sequence_length)
        lm_input.meta_info["src_rank"] = self.env_config["env_id"]

        input_messages = [item for items in self.rollout_cache.history for item in items["messages"]]

        lm_output: DataProto = self.llm_proxy.generate(messages=input_messages,
                                                       lm_input=lm_input,
                                                       generation_config=generation_config)

        if lm_output is None:
            return DataProto(meta_info={"stop_reason": GenerateStopReason.ABORT})

        response_ids = lm_output.batch['responses'][0]
        response_ids = response_ids.tolist()
        content = self.rollout_cache.history[-1]

        if not content.get("team_decision_traj", None):
            content["team_decision_traj"] = []
        content["team_decision_traj"].append({"role": role})

        if "infer_logprobs" in lm_output.batch.keys():
            infer_logprobs = lm_output.batch['infer_logprobs'][0][-len(response_ids):]
            content["team_decision_traj"][-1]["infer_logprobs"] = infer_logprobs.tolist()

        content["team_decision_traj"][-1]["response_ids"] = response_ids
        content["team_decision_traj"][-1]["messages"].append({"role": "assistant", "content": self.tokenizer.decode(response_ids, skip_special_tokens=True)})
        lm_output.meta_info["stop_reason"] = GenerateStopReason.FINISH
        return lm_output
    
    def make_decision(self, rollout_cache: RolloutCache):
        self.rollout_cache.frames = list()
        orchestra_config = self.pipeline_config.orchestra_args
        orchestra_config.reset_edges_counter()
        orchestra_config.reset_nodes_counter()
        edges_map = orchestra_config.edges_map
        orchestra_map = deque(edges_map[orchestra_config.start]['node'])
        while orchestra_map:
            node = orchestra_map.popleft()

            lm_output = self._make_decision(rollout_cache, node.role)
            response = self.rollout_cache.history["messages"][-1]['content']

            response_cache: ResponseCache = node.parser(response)
            lm_output.non_tensor_batch['response_cache'] = response_cache
            lm_output.non_tensor_batch['role'] = node.role
            self.rollout_cache.frames.append(lm_output)
            
            edges = edges_map[node.role]['edges']
            edges_num = len(edges)
            for eid in range(edges_num):
                edge = edges[eid]
                if response_cache.condition == edge.condition and edge.counter > 0:
                    mask = True
                    edge.counter -= 1
                else:
                    mask = False

                if edge.to_agent == "terminal":
                    break
                
                if mask:
                    edges_map[edge.to_agent]['node'].context.append(lm_output)
                    orchestra_map.append(edges_map[edge.to_agent]['node'])
            else:
                continue
            break
        
        return self.rollout_cache.frames[-1]

    def format_messages(self, rollout_cache: RolloutCache, role: str) -> DataProto:
        node = self.pipeline_config.orchestra_args.nodes_map[role]
        agent_system_template = node.agent_system_template
        agent_template = node.agent_template

        team_context = ""
        for cid in range(len(node.context)):
            team_context += self.team_context_template.format(role=role, response=node.context[cid]['response_cache'].team_context)

        current_cache = rollout_cache.history[-1]
        memory_history = []
        if "history_length" in self.cfg_template:
            memory_history = rollout_cache.history[-self.cfg_template["history_length"]:-1]
        env_instruction = rollout_cache.history[0]["env_instruction"]
        sar_history = []
        for history_step, entry in enumerate(memory_history):
            action = entry.get('action_content', entry.get('action_content', entry.get('llm_response')))
            action_is_valid = entry['metrics'].get("action_is_valid", True)
            if not action_is_valid:
                action += "(IMPORTANT TIPS: this action is not valid, your new response *must* strictly adhere to the format according to env instructions.)"
                sar_history.append(f"(step: {self.rollout_cache.step - len(memory_history) + history_step + 1}, observation: {entry['observation']}, action: {action}, reward: {entry['reward']})")

        current_observation = current_cache["observation"]
        render_dict = {"env_instruction": env_instruction, "history": ", ".join(sar_history)}
        if contains_renderable_field(agent_template, "step_count"):
            render_dict["step_count"] = self.rollout_cache.step
        if contains_renderable_field(agent_template, "history_length"):
            render_dict["history_length"] = len(memory_history)
        if contains_renderable_field(agent_template, "current_step"):
            render_dict["current_step"] = self.rollout_cache.step + 1
        if contains_renderable_field(agent_template, "current_observation"):
            render_dict["current_observation"] = current_observation
        if contains_renderable_field(agent_template, "max_response_length"):
            render_dict["max_response_length"] = self.env_config["max_tokens_per_step"]
        if contains_renderable_field(agent_template, "team_context"):
            render_dict["team_context"] = team_context
        
        messages = []
        if agent_system_template is not None:
            messages.append({"role": "system", "content": agent_system_template})
        messages.append({"role": "user", "content": agent_template.format(**render_dict)})
        prompt_ids = custom_apply_chat_template(messages=messages, tokenizer=self.tokenizer, add_generation_prompt=True)
        input_ids = torch.tensor(prompt_ids, dtype=torch.long).unsqueeze(0)
        attention_mask = torch.tensor([1] * input_ids.shape[1], dtype=torch.long).unsqueeze(0)
        position_ids = attention_mask.cumsum(dim=-1) - 1
        lm_input = DataProto()
        lm_input.batch = TensorDict({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }, batch_size=input_ids.shape[0])
        current_cache["team_decision_traj"][-1]["prompt_ids"] = prompt_ids
        current_cache["team_decision_traj"][-1]['state_hash'] = compute_object_hash(current_observation)
        current_cache["team_decision_traj"][-1]['messages'] = messages
        return lm_input

    def formulate_rollouts(self, rollout_cache: RolloutCache):
        """
        Construct step-wise training samples from the collected trajectory.
        """
        if 'observation' in rollout_cache.history[-1]:
            rollout_cache.history.pop(-1)

        samples: List[DataProto] = []
        episode_score = sum([i['reward'] for i in self.rollout_cache.history])
        for step, history in enumerate(rollout_cache.history):

            team_decision_traj = history['team_decision_traj']
            team = []
            for team_history in team_decision_traj:
                if team_history['role'] not in team:
                    team.append(team_history['role'])
            team_reward = {k:round(history['reward']/len(team), 1) for k in team}

            for team_history in team_decision_traj:
                token_ids = team_history["prompt_ids"] + team_history["response_ids"]
                response_masks = [0] * len(team_history["prompt_ids"]) + [1] * len(team_history["response_ids"])
                input_ids =torch.tensor(token_ids, dtype=torch.long).unsqueeze(0)
                attention_mask = torch.tensor([1] * len(token_ids), dtype=torch.long).unsqueeze(0)
                response_mask = torch.tensor(response_masks, dtype=torch.bool).unsqueeze(0)
                infer_logprobs = []
                if "infer_logprobs" in team_history:
                    infer_logprobs = [0] * len(team_history["prompt_ids"]) + team_history["infer_logprobs"]

                first_response_idx = response_masks.index(1)
                prompt_masks = [1] * first_response_idx + [0] * (len(token_ids) - first_response_idx)
                prompt_mask = torch.tensor(prompt_masks, dtype=torch.bool).unsqueeze(0)
                score_tensor = torch.tensor([0] * len(token_ids), dtype=torch.float).unsqueeze(0)
                score_tensor[0][-1] = team_reward[team_history['role']]
                # Huggingface Transformers prefer position_ids to be 0-based.
                # Attn Mask: [1, 1, 1, ..., 1, 0, 0, ..., 0]
                # cumsum: [1, 2, 3, ..., n, n+1, n+1, ..., n+1]
                # cumsum - 1: [0, 1, 2, ..., n-1, n, n, ..., n]
                position_ids = attention_mask.cumsum(dim=-1) - 1

                input_ids = pad_to_length(input_ids, length=self.pipeline_config.sequence_length, pad_value=self.tokenizer.pad_token_id)
                attention_mask = pad_to_length(attention_mask, length=self.pipeline_config.sequence_length, pad_value=0)
                position_ids = pad_to_length(position_ids, length=self.pipeline_config.sequence_length, pad_value=0)
                response_mask = pad_to_length(response_mask, length=self.pipeline_config.sequence_length, pad_value=0)
                prompt_mask = pad_to_length(prompt_mask, length=self.pipeline_config.sequence_length, pad_value=0)
                score_tensor = pad_to_length(score_tensor, length=self.pipeline_config.sequence_length, pad_value=0)
                lm_input = DataProto(
                    batch=TensorDict(
                        {
                            "input_ids": input_ids,
                            "attention_mask": attention_mask,
                            "position_ids": position_ids,
                            "response_mask": response_mask,
                            "prompt_mask": prompt_mask,
                            "scores": score_tensor,
                        },
                        batch_size=input_ids.shape[0]),
                    non_tensor_batch={
                        "episode_scores": np.array([episode_score], dtype=object),
                        "step_scores": np.array([team_history["reward"]], dtype=object), # step-level reward, return by env
                        "tags": np.array([self.rollout_cache.tag], dtype=object),
                        "env_ids": np.array([self.rollout_cache.env_id], dtype=object),
                        "group_ids": np.array([self.rollout_cache.group_id], dtype=object),
                        "state_hash": np.array([team_history['state_hash']], dtype=object),
                        "step": np.array([step], dtype=object),
                    }
                )
                if len(infer_logprobs):
                    infer_logprobs = torch.tensor(infer_logprobs, dtype=torch.float).unsqueeze(0)
                    infer_logprobs = pad_to_length(infer_logprobs, length=self.pipeline_config.sequence_length, pad_value=0)
                    lm_input.batch["infer_logprobs"] = infer_logprobs[:, 1:]

                samples.append(lm_input)
        batch: DataProto = DataProto.concat(samples)

        response_length = batch.batch["response_mask"].float().sum(-1).mean().item()
        metrics_agg_mode = self.rollout_cache.history[-1].get('metrics_agg_mode', {})
        history_metrics = [item.get("metrics", {}) for item in self.rollout_cache.history]
        env_metric = aggregate_metrics(history_metrics=history_metrics, metrics_agg_mode=metrics_agg_mode)
        env_metric["num_actions"] = rollout_cache.step

        env_metric = {f"env/{rollout_cache.tag}/{k}": v for k, v in env_metric.items()}
        env_metric["env/response_length"] = response_length
        batch.meta_info = {"metrics": env_metric}
        return batch