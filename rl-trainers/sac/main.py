import asyncio
from utils import Logger, run_envs
from trainer import RLTrainerServer

if __name__ == "__main__":

    # Create trainer class
    trainer = RLTrainerServer()
    run_envs(num_envs = 1, url = "http://localhost:5500/dev/babylon-environments/Cube-Ball/Continous-SAC-Demo/Environment.html")

    try:
        asyncio.run(trainer.start_server())
        
    except Exception as e:
        Logger.logError(f"Error: {e}")
