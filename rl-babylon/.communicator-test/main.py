# install --> pip3 install -e . 
# for local package usage

import asyncio
from utils import run_envs

env_case = 1                                    # 1 --> single, 2 --> mult, 3 --> continous


if __name__ == "__main__":

    if env_case == 1:
        from single_env_test import RLTrainerServer     
        trainer_server = RLTrainerServer()
        run_envs(num_envs = 1, url = "http://localhost:5500/dev/babylon-environments/Cube-Ball/Vector-Obs/Environment.html")

    elif env_case ==2:
        from mult_env_test import RLTrainerServer
        trainer_server = RLTrainerServer(num_envs = 3)
        run_envs(num_envs = 3, url = "http://localhost:5500/babylon-environments/Cube-Ball/Vector-Obs/Environment.html")

    elif env_case ==3:
        from continous_env_test import RLTrainerServer
        trainer_server = RLTrainerServer()
        run_envs(num_envs = 1, url = "http://localhost:5500/babylon-environments/Cube-Ball/Continous-SAC-Demo/Environment.html")

    try:
        asyncio.run(trainer_server.start_server())
        
    except Exception as e:
      print(f"Error: {e}")
