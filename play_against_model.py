import os
import ray
import numpy as np
from poke_env.player import Player
from poke_env.environment import AbstractPlayerEnvironment  # for typing
from ray.rllib.algorithms.ppo import PPO
from rl_gt import ExampleEnv, base_config  # your env & config

# ── CHECKPOINT ──
CHECKPOINT_PATH = os.path.join(
    os.getcwd(),
    "experiments/multi_agent_ppo",
    "2026-01-01_02-37-37",
    "multi_agent",
    "PPO_showdown_e86a8_00000_0_2026-01-01_02-55-11",
    "checkpoint_001999"
)

# ── PPO OPPONENT ──
class PPOOpponent(Player):
    def __init__(self, algo, **kwargs):
        super().__init__(**kwargs)
        self.algo = algo

    def choose_move(self, battle):
        obs = self.embed_battle(battle)
        obs = np.expand_dims(obs, axis=0)
        action = self.algo.compute_single_action(obs, explore=False)
        return self.available_moves()[action]  # picks the move

# ── HUMAN PLAYER ──
class HumanPlayer(Player):
    def choose_move(self, battle):
        print(f"\nYour active Pokémon: {battle.active_pokemon}")
        moves = self.available_moves()
        for i, move in enumerate(moves):
            print(f"{i}: {move.name} ({move.current_pp} PP)")
        while True:
            idx = input("Choose move index: ")
            if idx.isdigit() and 0 <= int(idx) < len(moves):
                return moves[int(idx)]
            print("Invalid move, try again.")

# ── MAIN LOOP ──
def main():
    ray.init(ignore_reinit_error=True)

    # Load your PPO algorithm
    config = base_config(ExampleEnv.create_single_agent_env, "gen9randombattle")
    algo = config.build()
    algo.restore(CHECKPOINT_PATH)
    print(f"✅ Model restored from {CHECKPOINT_PATH}")

    # Instantiate players
    ppo_opponent = PPOOpponent(algo)
    human = HumanPlayer()

    # Environment for the battle
    env = ExampleEnv(battle_format="gen9randombattle", log_level=25, strict=False)

    print("\n=== Starting Battle! ===\n")
    # Start a single battle
    env.battle_against(human, ppo_opponent, n_battles=1)
    print("\n=== Battle finished! ===")

if __name__ == "__main__":
    main()
