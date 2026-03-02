from typing import Any, Dict, List, Optional
from enum import Enum

from poke_env.battle.field import Field
from poke_env.battle.observation import Observation
from poke_env.battle.pokemon import Pokemon as gymPokemon
from poke_env.battle.side_condition import SideCondition
from poke_env.battle.weather import Weather
from poke_env.battle.effect import Effect
from poke_env.battle.move import Move as gymMove
from poke_env.battle.pokemon_gender import PokemonGender
from poke_env.battle.pokemon_type import PokemonType
from poke_env.battle.status import Status

from utils import get_cls_attr, parse_enum


class AbstractBattle:
    # Battle state attributes
    _dynamax_turn: Optional[int] = None
    _opponent_dynamax_turn: Optional[int] = None
    _opponent_rating: Optional[int] = None
    _rating: Optional[int] = None
    _won: Optional[bool] = None

    # In game battle state attributes
    _weather: Dict[Weather, int] = {}
    _fields: Dict[Field, int] = {}  # set()
    _opponent_side_conditions: Dict[SideCondition, int] = {}  # set()
    _side_conditions: Dict[SideCondition, int] = {}  # set()
    _reviving: bool = False
    _opponent_used_mega_evolve = False
    _opponent_used_z_move = False
    _opponent_used_dynamax = False
    _opponent_used_tera = False
    _used_mega_evolve = False
    _used_z_move = False
    _used_dynamax = False
    _used_tera = False

    # Pokemon attributes
    _team: Dict[str, gymPokemon] = {}
    _opponent_team: Dict[str, gymPokemon] = {}


    @classmethod
    def parse(cls, battle):
        attributes = get_cls_attr(cls)
        obs = {}
        for attr in attributes:
            battle_attr = getattr(battle, attr)
            if not battle_attr:
                continue
            if isinstance(battle_attr, dict) and battle_attr:
                battle_attr_keys = list(battle_attr.keys())
                battle_attr_value = [battle_attr[k] for k in battle_attr_keys]
                battle_attr_len = len(battle_attr_keys)
                if isinstance(battle_attr_keys[0], Enum):
                    for id in range(battle_attr_len):
                        battle_attr_keys[id] = parse_enum(battle_attr_keys[id])
                elif isinstance(battle_attr_value[0], gymPokemon):
                    for id in range(battle_attr_len):
                        battle_attr_value[id] = Pokemon.parse(battle_attr_value[id])
                elif not isinstance(battle_attr_keys[0], int) and \
                    not isinstance(battle_attr_keys[0], str) and \
                    not isinstance(battle_attr_keys[0], bool) and \
                    not isinstance(battle_attr_value[0], int) and \
                    not isinstance(battle_attr_value[0], str) and \
                    not isinstance(battle_attr_value[0], bool):
                    raise ValueError(f"\nTODO:\n"
                                     f"attr: {attr}\n"
                                     f"battle_attr: {battle_attr}\n"
                                     f"key_type: {type(battle_attr_keys[0])}\n"
                                     f"value_type: {type(battle_attr_value[0])}")
                obs[attr] = {}
                for id in range(battle_attr_len):
                    obs[attr][battle_attr_keys[id]] = battle_attr_value[id]
            else:
                obs[attr] = battle_attr
        return obs


class Pokemon:
    # Species related attributes
    _base_stats: Dict[str, int]
    _heightm: int
    _possible_abilities: List[str]
    _species: str = ""
    _type_1: PokemonType
    _type_2: Optional[PokemonType] = None
    _weightkg: int

    # Individual related attributes
    _ability: Optional[str] = None
    _gender: Optional[PokemonGender] = None
    _level: int = 100
    _max_hp: Optional[int] = 0
    _moves: Dict[str, gymMove] = {}
    _name: Optional[str] = None
    _shiny: Optional[bool] = False

    # Battle related attributes
    _active: bool = False
    _boosts: Dict[str, int] = {
        "accuracy": 0,
        "atk": 0,
        "def": 0,
        "evasion": 0,
        "spa": 0,
        "spd": 0,
        "spe": 0,
    }
    _current_hp: Optional[int] = 0
    _effects: Dict[Effect, int] = {}
    _first_turn: bool = False
    _terastallized: bool = False
    _terastallized_type: Optional[PokemonType] = None
    _item: Optional[str] = "unknown_item"
    _last_request: Optional[Dict[str, Any]] = {}
    _last_details: str = ""
    _must_recharge: bool = False
    _preparing_move: Optional[gymMove] = None
    _preparing_target: Optional[bool | gymPokemon] = None
    _protect_counter: int = 0
    _revealed: bool = False
    _stats: Dict[str, Optional[int]] = {
        "hp": None,
        "atk": None,
        "def": None,
        "spa": None,
        "spd": None,
        "spe": None,
    }
    _status: Optional[Status] = None
    _status_counter: int = 0
    _temporary_ability: Optional[str] = None
    _temporary_types: List[PokemonType] = []

    @classmethod
    def parse(cls, pokemon):
        attributes = get_cls_attr(cls)
        obs = {}
        for attr in attributes:
            pokemon_attr = getattr(pokemon, attr)
            if not pokemon_attr:
                continue
            if isinstance(pokemon_attr, dict) and pokemon_attr:
                pokemon_attr_keys = list(pokemon_attr.keys())
                pokemon_attr_value = [pokemon_attr[k] for k in pokemon_attr_keys]
                pokemon_attr_len = len(pokemon_attr_keys)
                if isinstance(pokemon_attr_keys[0], Enum):
                    for id in range(pokemon_attr_len):
                        pokemon_attr_keys[id] = parse_enum(pokemon_attr_keys[id])
                elif isinstance(pokemon_attr_value[0], gymMove):
                    for id in range(pokemon_attr_len):
                        pokemon_attr_value[id] = Move.parse(pokemon_attr_value[id])
                elif not isinstance(pokemon_attr_keys[0], int) and \
                    not isinstance(pokemon_attr_keys[0], str) and \
                    not isinstance(pokemon_attr_keys[0], bool) and \
                    not isinstance(pokemon_attr_value[0], int) and \
                    not isinstance(pokemon_attr_value[0], str) and \
                    not isinstance(pokemon_attr_value[0], bool):
                    raise ValueError(f"\nTODO:\n"
                                     f"attr: {attr}\n"
                                     f"pokemon_attr: {pokemon_attr}\n"
                                     f"key_type: {type(pokemon_attr_keys[0])}\n"
                                     f"value_type: {type(pokemon_attr_value[0])}")
                obs[attr] = {}
                for id in range(pokemon_attr_len):
                    obs[attr][pokemon_attr_keys[id]] = pokemon_attr_value[id]
            elif isinstance(pokemon_attr, List) and pokemon_attr:
                pokemon_attr_len = len(pokemon_attr)
                if isinstance(pokemon_attr[0], Enum):
                    for id in range(pokemon_attr_len):
                        pokemon_attr[id] = parse_enum(pokemon_attr[id])
                obs[attr] = pokemon_attr
            elif isinstance(pokemon_attr, Enum) and pokemon_attr:
                obs[attr] = parse_enum(pokemon_attr)
            else:
                obs[attr] = pokemon_attr
        return obs
    

class Move:
    _id: str = ""
    _base_power_override = None
    _gen: int = -1

    _current_pp: int = -1
    _is_empty: bool = False

    _dynamaxed_move = None

    @classmethod
    def parse(cls, move):
        attributes = get_cls_attr(cls)
        obs = {}
        for attr in attributes:
            move_attr = getattr(move, attr)
            if not move_attr:
                continue
            obs[attr] = move_attr
        return obs
    

class DoubleBattle:
    # Turn choice attributes
    #_available_moves: List[List[gymMove]] = [[], []]
    _available_switches: List[List[gymPokemon]] = [[], []]
    _can_dynamax: List[bool] = [False, False]
    _can_mega_evolve: List[bool] = [False, False]
    _can_tera: List[bool] = [False, False]
    _can_z_move: List[bool] = [False, False]
    _force_switch: List[bool] = [False, False]
    _maybe_trapped: List[bool] = [False, False]
    _trapped: List[bool] = [False, False]

    # Battle state attributes
    _active_pokemon: Dict[str, gymPokemon] = {}
    _opponent_active_pokemon: Dict[str, gymPokemon] = {}

    # Other
    _move_to_pokemon_id: Dict[gymMove, str] = {}

    @classmethod
    def parse(cls, battle):
        attributes = get_cls_attr(cls)
        obs = {}
        for attr in attributes:
            battle_attr = getattr(battle, attr)
            if not battle_attr:
                continue
            if isinstance(battle_attr, dict) and battle_attr:
                battle_attr_keys = list(battle_attr.keys())
                battle_attr_value = [battle_attr[k] for k in battle_attr_keys]
                battle_attr_len = len(battle_attr_keys)
                if isinstance(battle_attr_keys[0], gymMove):
                    for id in range(battle_attr_len):
                        battle_attr_keys[id] = Move.parse(battle_attr_keys[id])
                elif isinstance(battle_attr_value[0], gymPokemon):
                    for id in range(battle_attr_len):
                        battle_attr_value[id] = Pokemon.parse(battle_attr_value[id])
                elif not isinstance(battle_attr_keys[0], int) and \
                    not isinstance(battle_attr_keys[0], str) and \
                    not isinstance(battle_attr_keys[0], bool) and \
                    not isinstance(battle_attr_value[0], int) and \
                    not isinstance(battle_attr_value[0], str) and \
                    not isinstance(battle_attr_value[0], bool):
                    raise ValueError(f"\nTODO:\n"
                                     f"attr: {attr}\n"
                                     f"battle_attr: {battle_attr}\n"
                                     f"key_type: {type(battle_attr_keys[0])}\n"
                                     f"value_type: {type(battle_attr_value[0])}")
                obs[attr] = {}
                for id in range(battle_attr_len):
                    obs[attr][battle_attr_keys[id]] = battle_attr_value[id]
            elif isinstance(battle_attr, List) and battle_attr:
                battle_attr_len = len(battle_attr)
                if isinstance(battle_attr[0], List):
                    if isinstance(battle_attr[0][0], gymMove):
                        for id in range(battle_attr_len):
                            battle_attr_value_len = len(battle_attr[id])
                            for value_id in range(battle_attr_value_len):
                                battle_attr[id][value_id] = Move.parse(battle_attr[id][value_id])
                    if isinstance(battle_attr[0][0], gymPokemon):
                        for id in range(battle_attr_len):
                            battle_attr_value_len = len(battle_attr[id])
                            for value_id in range(battle_attr_value_len):
                                battle_attr[id][value_id] = Pokemon.parse(battle_attr[id][value_id])
                obs[attr] = battle_attr
            else:
                obs[attr] = battle_attr
        return obs