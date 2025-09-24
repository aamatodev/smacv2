from __future__ import absolute_import, division, print_function

import time
from os import replace

import numpy as np
import torch
from absl import logging
from smacv2.env import StarCraft2Env
from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper

from src.offline.smac_model.graph_smac_dataset import nodes_from_state_vector
from src.offline.smac_model.smacv2contrastivemodel import SMACV2GraphContrastiveModel
from src.utlis.graph_utils import generate_graph

logging.set_verbosity(logging.DEBUG)


def main():
    distribution_config = {
        "n_units": 5,
        "n_enemies": 5,
        "team_gen": {
            "dist_type": "weighted_teams",
            "unit_types": ["stalker", "zealot", "colossus"],
            "weights": [0.45, 0.45, 0.1],
            "observe": True
        },

        "start_positions": {
            "dist_type": "surrounded_and_reflect",
            "p": 0.5,
            "map_x": 32,
            "map_y": 32,
        }
    }

    env = StarCraftCapabilityEnvWrapper(
        capability_config=distribution_config,
        map_name="10gen_protoss",
        debug=False,
        conic_fov=False,
        use_unit_ranges=True,
        min_attack_range=2,
        obs_own_pos=True,
        heuristic_ai=True,
        fully_observable=True,
    )

    env_info = env.get_env_info()

    n_actions = env_info["n_actions"]
    n_agents = env_info["n_agents"]
    cap_size = env_info["cap_shape"]
    sge_model = SMACV2GraphContrastiveModel(device="cpu", d_node_in=9, enemy_feature_idx=[])
    sge_model.load_state_dict(torch.load("/home/aamato/Documents/marl/goals-as-graphs/src/offline/checkpoints_graph/model_epoch_56.pth", map_location="cpu"))
    sge_model.eval()
    n_episodes = 10
    print("Training episodes")
    env.reset()
    for e in range(n_episodes):
        env.reset()
        terminated = False
        episode_reward = 0
        state_features = env.get_state_feature_names()
        obs_features = env.get_obs_feature_names()

        while not terminated:
            obs = env.get_obs()
            print(f"Obs size: {obs[0].shape}")
            state = env.get_state()
            cap = env.get_capabilities()
            # env.render()  # Uncomment for rendering

            actions = []
            for agent_id in range(n_agents):
                avail_actions = env.get_avail_agent_actions(agent_id)
                avail_actions_ind = np.nonzero(avail_actions)[0]
                action = np.random.choice(avail_actions_ind)
                actions.append(action)

            reward, terminated, info = env.step(actions)

            # agents_obs = torch.tensor(info["full_obs"], dtype=torch.float32)
            # if torch.any(agents_obs.sum(dim=1) == 0):
            #     print("Zero obs, skipping")
                # agents_obs[agents_obs.sum(dim=1) == 0] = -torch.ones(agents_obs.shape[-1])
            # agents_obs = agents_obs.reshape(-1, agents_obs.shape[-1])  # Flatten batch dimensions
            x_nodes, ally_mask = nodes_from_state_vector(torch.tensor(state), state_features)
            graphs_from_batch = generate_graph(batch_size=1,
                                               node_features=x_nodes,
                                               edge_attr=None,
                                               n_agents=10,
                                               device="cpu",
                                               use_radius=False)
            graphs_from_batch["ally_mask"] = ally_mask
            embeddings, final_embeddings, current_state, goal_state = sge_model(graphs_from_batch)

            similarity = torch.nn.functional.cosine_similarity(embeddings, final_embeddings, dim=-1)
            print(f"Similarity: {similarity}")
            env.render()
            time.sleep(0.15)
            episode_reward += reward


        # print("Total reward in episode {} = {}".format(e, episode_reward))
        assert len(state) == len(state_features)
        assert len(obs[0]) == len(obs_features)


if __name__ == "__main__":
    main()
