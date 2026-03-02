from typing import Any, Awaitable, Dict, Optional, Tuple, Union
import random

import gem
from gymnasium import Env

from poke_env.environment.env import ActionType, ObsType, PokeEnv
from poke_env.player.player import Player
from poke_env.player.baselines import (
    MaxBasePowerPlayer,
    RandomPlayer,
    SimpleHeuristicsPlayer,
)
from poke_env.ps_client import ServerConfiguration, AccountConfiguration

from doubles_env import DoublesEnv
from singles_env import SinglesEnv
from utils import parse_action_func


MAX_LEN_OF_USER_NAME = 18

BattleEnvs = {
    "single": SinglesEnv,
    "double": DoublesEnv
}

Opponents = {
    "Random": RandomPlayer,
    "MaxBasePower": MaxBasePowerPlayer,
    "SimpleHeuristics": SimpleHeuristicsPlayer
}

class SingleAgentPokemonBattleEnv(Env[ObsType, ActionType]):
    def __init__(self, 
                 battle_type: str = "single",
                 battle_format: str = "gen8randombattle",
                 log_level: int = 25,
                 save_replays: Union[bool, str] = False,
                 accept_open_team_sheet: Optional[bool] = False,
                 start_timer_on_battle_start: bool = False,
                 start_listening: bool = True,
                 open_timeout: Optional[float] = 10.0,
                 ping_interval: Optional[float] = 20.0,
                 ping_timeout: Optional[float] = 20.0,
                 challenge_timeout: Optional[float] = 60.0,
                 server_ip: str = "localhost",
                 server_port: str = "8000",
                 opponent_id: str = "MaxBasePower",
                 rule=None):
        CustomServerConfiguration = ServerConfiguration(
            f"ws://{server_ip}:{server_port}/showdown/websocket",
            "https://play.pokemonshowdown.com/action.php?",
        )
        
        battle_type_len = len(battle_type)
        over_len = MAX_LEN_OF_USER_NAME-battle_type_len-1
        assert over_len > 0, f"len of {battle_type} is over {MAX_LEN_OF_USER_NAME-2}."
        user1_id = "".join(random.sample('zyxwvutsrqponmlkjihgfedcba',over_len))
        user2_id = "".join(random.sample('zyxwvutsrqponmlkjihgfedcba',over_len))
        user3_id = "".join(random.sample('zyxwvutsrqponmlkjihgfedcba',over_len))
        account_configuration1 = AccountConfiguration(
            username=f"{battle_type} {user1_id}",
            password=None)
        account_configuration2 = AccountConfiguration(
            username=f"{battle_type} {user2_id}",
            password=None)
        account_configuration3 = AccountConfiguration(
            username=f"{battle_type} {user3_id}",
            password=None)

        if battle_type in BattleEnvs.keys():
            self.env = BattleEnvs[battle_type](
                account_configuration1=account_configuration1,
                account_configuration2=account_configuration2,
                battle_format=battle_format,
                log_level=log_level,
                save_replays=save_replays,
                server_configuration=CustomServerConfiguration,
                accept_open_team_sheet=accept_open_team_sheet,
                start_timer_on_battle_start=start_timer_on_battle_start,
                start_listening=start_listening,
                open_timeout=open_timeout,
                ping_interval=ping_interval,
                ping_timeout=ping_timeout,
                challenge_timeout=challenge_timeout)
        else:
            raise ValueError(f"battle_type: {battle_type} not in valid list of battle_types {list(BattleEnvs.keys())}")

        if opponent_id in Opponents.keys():
            self.opponent = Opponents[opponent_id](
                account_configuration=account_configuration3,
                battle_format=battle_format,
                log_level=log_level,
                save_replays=save_replays,
                server_configuration=CustomServerConfiguration,
                accept_open_team_sheet=accept_open_team_sheet,
                start_timer_on_battle_start=start_timer_on_battle_start,
                start_listening=start_listening,
                open_timeout=open_timeout,
                ping_interval=ping_interval,
                ping_timeout=ping_timeout)
        else:
            raise ValueError(f"opponent_id: {opponent_id} not in valid list of opponent_id {list(Opponents.keys())}")

        self.observation_space = list(self.env.observation_spaces.values())[0]
        self.action_space = list(self.env.action_spaces.values())[0]

    def step(
        self, action: str
    ) -> Tuple[ObsType, float, bool, bool, Dict[str, Any]]:
        """Run one timestep of the environment's dynamics.

        Takes an action from the main agent and automatically generates an action
        for the opponent using the opponent's choose_move method.

        :param action: Action from the main agent.
        :type action: ActionType
        :return: Tuple of (observation, reward, terminated, truncated, info) for the main agent.
        :rtype: Tuple[ObsType, float, bool, bool, Dict[str, Any]]
        """
        assert self.env.battle2 is not None
        opp_order = self.opponent.choose_move(self.env.battle2)
        assert not isinstance(opp_order, Awaitable)
        opp_action = self.env.order_to_action(
            opp_order, self.env.battle2, fake=self.env.fake, strict=self.env.strict
        )
        # TODO
        action = parse_action_func(action)
        actions = {
            self.env.agent1.username: action,
            self.env.agent2.username: opp_action,
        }
        obs, rewards, terms, truncs, infos = self.env.step(actions)
        return (
            obs[self.env.agent1.username],
            rewards[self.env.agent1.username],
            terms[self.env.agent1.username],
            truncs[self.env.agent1.username],
            infos[self.env.agent1.username],
        )

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[ObsType, Dict[str, Any]]:
        obs, infos = self.env.reset(seed, options)
        self._np_random = self.env._np_random
        return obs[self.env.agent1.username], infos

    def render(self, mode="human"):
        return self.env.render(mode)

    def close(self):
        self.env.close()


if __name__ == "__main__":
    gem.register("pokemonbattle", entry_point="env:SingleAgentPokemonBattleEnv")
    env: SingleAgentPokemonBattleEnv = gem.make(
        env_id="pokemonbattle", 
        opponent_id="Random", 
        battle_type="double",
        battle_format="gen9randomdoublesbattle")
    obs, info = env.reset(seed=42)
    with open("../../../../../data/pokemon_battle_obs_012101.json", 'w') as f:
        f.write(obs)
    done = False
    while not done:
        action = input("action>")
        observations, reward, terminated, truncated, _ = env.step(action)
        print(observations)
        done = terminated or truncated
        if done:
            env.close()