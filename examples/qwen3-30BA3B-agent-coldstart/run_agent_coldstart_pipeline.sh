#!/bin/bash
set +x


ROLL_PATH="/workspace/ROLL-main"
LLM_RL_PATH="/workspace/extended/llm-rl"
export PYTHONPATH="$LLM_RL_PATH:$ROLL_PATH:$PYTHONPATH"
CONFIG_PATH=$(basename $(dirname $0))
python examples/start_agentic_coldstart_pipeline.py --config_path $CONFIG_PATH  --config_name agentic_val_frozen_lake_single_node_coldstart_megatron
