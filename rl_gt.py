"""
PPO training for poke-env using Ray RLlib
========================================

Features:
- Single-agent & multi-agent training
- TensorBoard logging
- Automatic experiment versioning
- Periodic checkpointing
- Resume support
- Single-file, poke-env–style example

Author: You
"""

from typing import Any, Dict, Optional
import os
import json
from datetime import datetime

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

import ray
from ray import tune
from ray.tune import RunConfig  # <<< correct import
from ray.air import CheckpointConfig
from ray.rllib.algorithms import PPOConfig
from ray.rllib.core import Columns
from ray.rllib.core.rl_module import RLModuleSpec
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.env import ParallelPettingZooEnv
from ray.tune.registry import register_env

from gymnasium.spaces import Box, Discrete, Space

from poke_env.battle import AbstractBattle, Battle
from poke_env.environment import SingleAgentWrapper, SinglesEnv
from poke_env.player import RandomPlayer


# ============================================================
# Environment
# ============================================================

class ExampleEnv(SinglesEnv[npt.NDArray[np.float32]]):
    LOW = [-1, -1, -1, -1, 0, 0, 0, 0, 0, 0]
    HIGH = [3, 3, 3, 3, 4, 4, 4, 4, 1, 1]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observation_spaces = {
            agent: Box(
                np.array(self.LOW, dtype=np.float32),
                np.array(self.HIGH, dtype=np.float32),
                dtype=np.float32,
            )
            for agent in self.possible_agents
        }

    @classmethod
    def create_single_agent_env(cls, config: Dict[str, Any]):
        env = cls(
            battle_format=config["battle_format"],
            log_level=25,
            open_timeout=None,
            strict=False,
        )
        opponent = RandomPlayer(start_listening=False)
        return SingleAgentWrapper(env, opponent)

    @classmethod
    def create_multi_agent_env(cls, config: Dict[str, Any]):
        env = cls(
            battle_format=config["battle_format"],
            log_level=25,
            open_timeout=None,
            strict=False,
        )
        return ParallelPettingZooEnv(env)

    def calc_reward(self, battle) -> float:
        return self.reward_computing_helper(
            battle,
            fainted_value=2.0,
            hp_value=1.0,
            victory_value=30.0,
        )

    def embed_battle(self, battle: AbstractBattle):
        assert isinstance(battle, Battle)

        moves_base_power = -np.ones(4)
        moves_dmg_multiplier = np.ones(4)

        for i, move in enumerate(battle.available_moves):
            moves_base_power[i] = move.base_power / 100
            if battle.opponent_active_pokemon:
                moves_dmg_multiplier[i] = move.type.damage_multiplier(
                    battle.opponent_active_pokemon.type_1,
                    battle.opponent_active_pokemon.type_2,
                    type_chart=battle.opponent_active_pokemon._data.type_chart,
                )

        fainted_team = len([m for m in battle.team.values() if m.fainted]) / 6
        fainted_opponent = len(
            [m for m in battle.opponent_team.values() if m.fainted]
        ) / 6

        return np.float32(
            np.concatenate(
                [
                    moves_base_power,
                    moves_dmg_multiplier,
                    [fainted_team, fainted_opponent],
                ]
            )
        )


# ============================================================
# RL Module
# ============================================================

class ActorCriticModule(TorchRLModule, ValueFunctionAPI):
    def __init__(
        self,
        observation_space: Space,
        action_space: Space,
        inference_only: bool,
        model_config: Dict[str, Any],
        catalog_class: Any,
    ):
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            inference_only=inference_only,
            model_config=model_config,
            catalog_class=catalog_class,
        )

        self.encoder = nn.Sequential(
            nn.Linear(10, 128),
            nn.ReLU(),
        )
        self.actor = nn.Linear(128, action_space.n)
        self.critic = nn.Linear(128, 1)

    def _forward(self, batch: Dict[str, Any], **kwargs):
        obs = batch[Columns.OBS]
        embeddings = self.encoder(obs)
        logits = self.actor(embeddings)
        return {
            Columns.EMBEDDINGS: embeddings,
            Columns.ACTION_DIST_INPUTS: logits,
        }

    def compute_values(self, batch, embeddings=None):
        if embeddings is None:
            embeddings = self.encoder(batch[Columns.OBS])
        return self.critic(embeddings).squeeze(-1)


# ============================================================
# Utilities
# ============================================================

def experiment_dir(name: str) -> str:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = os.path.join("experiments", name, ts)
    os.makedirs(path, exist_ok=True)
    return path


def save_config(config: PPOConfig, path: str):
    """
    Save a JSON-serializable snapshot of the experiment configuration.

    NOTE:
    RLlib configs contain non-serializable objects (classes, callables).
    We explicitly store only the relevant hyperparameters.
    """

    safe_config = {
        "algorithm": "PPO",
        "env": config.env,
        "env_config": config.env_config,
        "training": {
            "gamma": config.gamma,
            "lr": config.lr,
            "train_batch_size": config.train_batch_size,
            "minibatch_size": config.minibatch_size,
            "num_epochs": config.num_epochs,
        },
        "resources": {
            "num_learners": config.num_learners,
        },
        "framework": "torch",
    }

    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(safe_config, f, indent=2)



def base_config(env_creator, battle_format: str) -> PPOConfig:
    register_env("showdown", env_creator)

    return (
        PPOConfig()
        .environment(
            "showdown",
            env_config={"battle_format": battle_format},
            disable_env_checking=True,
        )
        .learners(num_learners=1)
        .rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=ActorCriticModule,
                observation_space=Box(
                    np.array(ExampleEnv.LOW, dtype=np.float32),
                    np.array(ExampleEnv.HIGH, dtype=np.float32),
                    dtype=np.float32,
                ),
                action_space=Discrete(26),
                model_config={},
            )
        )
        .training(
            gamma=0.99,
            lr=1e-3,
            train_batch_size=1024,
            minibatch_size=64,
            num_epochs=10,
        )
    )


# ============================================================
# Training Entry Points
# ============================================================

def single_agent_train(resume_from: Optional[str] = None):
    ray.init(ignore_reinit_error=True)

    # <<< decide whether to resume or create new
    if resume_from is None:
        exp_dir = experiment_dir("single_agent_ppo")
        resume = False
    else:
        exp_dir = resume_from
        resume = True

    storage_path = os.path.abspath(exp_dir)

    config = base_config(
        ExampleEnv.create_single_agent_env,
        "gen9randombattle",
    )

    if not resume:
        save_config(config, exp_dir)

    tune.Tuner(
        "PPO",
        param_space=config.to_dict(),
        run_config=RunConfig(
            name="single_agent",
            storage_path=storage_path,
            stop={"training_iteration": 400 if resume else 200},
            checkpoint_config=CheckpointConfig(
                checkpoint_frequency=5,
                checkpoint_at_end=True,
                num_to_keep=3,
            ),
        ),
    ).fit()

def multi_agent_train(resume_from: Optional[str] = None):
    ray.init(ignore_reinit_error=True)

    # <<< decide whether to resume or create new
    if resume_from is None:
        exp_dir = experiment_dir("multi_agent_ppo")
        resume = False
    else:
        exp_dir = resume_from
        resume = True

    storage_path = os.path.abspath(exp_dir)

    config = base_config(
        ExampleEnv.create_multi_agent_env,
        "gen9randombattle",
    )

    # ---- multi-agent setup (MUST be identical across runs)
    config = config.multi_agent(
        policies={"shared_policy"},
        policy_mapping_fn=lambda *_: "shared_policy",
        policies_to_train=["shared_policy"],
    )

    if not resume:
        save_config(config, exp_dir)
    else :
        print("RESUMEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE")

    tune.Tuner(
        "PPO",
        param_space=config.to_dict(),
        run_config=RunConfig(
            name="multi_agent",
            storage_path=storage_path,
            stop={"training_iteration": 2 if resume else 200},
            checkpoint_config=CheckpointConfig(
                checkpoint_frequency=5,
                checkpoint_at_end=True,
                num_to_keep=3,
            ),
        ),
    ).fit()


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    # single_agent_train(
        # resume_from="experiments/single_agent_ppo/2025-12-29_23-15-27"
    # )
    multi_agent_train(resume_from="experiments/multi_agent_ppo/2026-01-01_02-37-37")
