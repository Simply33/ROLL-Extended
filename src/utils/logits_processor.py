from typing import Any

import torch

from vllm import SamplingParams
from vllm.v1.sample.logits_processor import (
    AdapterLogitsProcessor,
    RequestLogitsProcessor,
)
from modelscope import AutoTokenizer

class ThinkingBudgetProcessor:

    def __init__(
            self, 
            num_think_tokens: int, 
            think_start_token: int,
            think_end_token: int) -> None:
        self.num_think_tokens = num_think_tokens
        self.think_start_token = think_start_token
        self.think_end_token = think_end_token
        model_path = "/root/.cache/modelscope/hub/models/Qwen/Qwen3-4B-Thinking-2507"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.thinking_end = "\nOK, stop thinking, let's choice the action.</think>\n"
        self.thinking_end = self.tokenizer.encode(self.thinking_end)

    def __call__(
        self,
        input_ids: list[int],
        logits: torch.Tensor,
    ) -> torch.Tensor:
        
        for i in range(len(self.thinking_end)):
            if len(input_ids) == self.num_think_tokens+i:
                logits = torch.full_like(logits, float('-inf'))
                logits[self.thinking_end[i]] = 1.0
                
        return logits 
        
        if len(input_ids) > 0:
            responses = self.tokenizer.batch_decode(input_ids, skip_special_tokens=False)
            if "</think>" in responses:
                print(responses)

        try:
            # Find the position of the last <think> token
            think_start_pos = len(input_ids) - 1 - input_ids[::-1].index(self.think_start_token)
        except:
            return logits

        if self.think_end_token in input_ids:
            think_end_pos = len(input_ids) - 1 - input_ids[::-1].index(self.think_end_token)
            if think_end_pos > think_start_pos:
                return logits
        
        # Calculate number of tokens since <think>
        tokens_since_think = len(input_ids) - think_start_pos - 1
        
        # If we've reached the maximum thinking length, force </think>
        if tokens_since_think >= self.num_think_tokens:
            # Set all other logits to -inf except for </think>
            logits = torch.full_like(logits, 0.0)
            logits[self.think_end_token] = 1.0
                
        return logits 


class WrappedThinkingBudgetProcessor(AdapterLogitsProcessor):
    @classmethod
    def validate_params(cls, params: SamplingParams):
        target_token: Any | None = params.extra_args and params.extra_args.get(
            "target_token"
        )
        if target_token is not None and not isinstance(target_token, int):
            raise ValueError(f"target_token value {target_token} is not int")

    def is_argmax_invariant(self) -> bool:
        return False

    def new_req_logits_processor(
        self,
        params: SamplingParams,
    ) -> RequestLogitsProcessor | None:
        """
        Args:
          params: per-request sampling params

        Returns:
          `Callable` request logits processor, or None
        """
        num_think_tokens = int(params.max_tokens*0.5)
        think_start_token = 151667
        think_end_token = 151668
        return ThinkingBudgetProcessor(num_think_tokens, think_start_token, think_end_token)
