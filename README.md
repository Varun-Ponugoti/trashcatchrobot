# Trash Catcher Robot

A 2D robot learns to catch objects thrown into a park and sort them into the
right half of its basket (recyclable or not). The environment is written in
pygame / Gymnasium, and the agent is a recurrent PPO (LSTM) that I implemented
from scratch and trained through a curriculum of increasingly harder stages.

<p align="center">
  <img src="assets/demo.gif" alt="The trained Stage 8 robot catching and sorting thrown objects, with trees blocking its view" width="600">
</p>
<p align="center"><em>The Stage 8 agent (battery, sensor noise and trees) on a test episode: 7 of 10 throws sorted.</em></p>

## Curriculum

| Stage | What is added | Environment | Notebook |
|---|---|---|---|
| 1 | Move to a flag and stop | `ppo/envs/env_s1.py` | `ppo/PPO_s1.ipynb` |
| 2 | Catch a thrown object | `ppo/envs/env_s2.py` | `ppo/PPO_s2.ipynb` |
| 3 | Air drag (four items with different mass and drag) | `ppo/envs/env_s3.py` | `ppo/PPO_s3.ipynb` |
| 4 | Sorting into the correct half of the basket | `ppo/envs/env_s4.py` | `ppo/PPO_s4.ipynb` |
| 5 | Sensor noise on the object position | `ppo/envs/env_s5.py` | `ppo/PPO_s5.ipynb` |
| 6 | Limited field of view (set aside) | `ppo/envs/env_s6.py` | `ppo/PPO_s6.ipynb` |
| 7 | Battery, 10 throws per episode | `ppo/envs/env_s7.py` | `ppo/PPO_s7.ipynb` |
| 8 | Occlusion by trees | `ppo/envs/env_s8.py` | `ppo/PPO_s8.ipynb` |

Each stage starts from the previous stage's trained model.

## Repository layout

```
tcrobot/
├── assets/                     # images for this README
├── ppo/                        # final approach: recurrent PPO curriculum
│   ├── PPO_s1.ipynb … PPO_s8.ipynb
│   ├── envs/                   # one environment file per stage
│   ├── plot.py                 # evaluation + plotting helpers
│   └── checkpoints/            # trained models (.pt) and training curves (_history.npy)
└── dqn_prototypes/             # early DQN / Double DQN experiments
    ├── 1_before_frame_stack/
    ├── 2_two_objects/
    └── 3_single_object/        # drag and wind-gust comparison
```

## Running

```bash
pip install -r requirements.txt
cd ppo
jupyter notebook PPO_s8.ipynb
```

Run the notebooks from inside `ppo/`: the first cell adds `envs/` to the
import path, and checkpoints are read from and saved to `ppo/checkpoints/`.
The DQN prototype notebooks are self-contained; run them from their own folder.

Checkpoint names: `ppo_stage{N}_seed{S}.pt` is the best model during training,
`…_final.pt` the last one, and `…_history.npy` the evaluation curve.
