import numpy as np
import pandas as pd
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EveryNTimesteps
import gym

class StressRemedyEnv(gym.Env):
    def __init__(self, database_connection, llm_model, rag_system):
        super(StressRemedyEnv, self).__init__()
        self.db = database_connection
        self.llm = llm_model
        self.rag = rag_system

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(N_STATE_FEATURES,),
            dtype=np.float32
        )

        self.action_space = gym.spaces.Discrete(NUM_REMEDIES)

        self.current_user_id = None
        self.current_episode_data = []

    def reset(self, user_id=None):
        if user_id:
            self.current_user_id = user_id
        else:
            self.current_user_id = self._get_next_training_user()

        initial_data = self._fetch_user_initial_state(self.current_user_id)
        self.current_state = self._process_data_to_state(initial_data)
        self.current_episode_data = []
        return self.current_state, {}

    def step(self, action):
        suggested_remedy_id = action

        next_state_data, reward_value, done_flag = self._get_next_state_and_reward_from_database(
            self.current_user_id,
            self.current_state,
            suggested_remedy_id
        )

        self.current_state = self._process_data_to_state(next_state_data)

        return self.current_state, reward_value, done_flag, False, {}


    def _fetch_user_initial_state(self, user_id):
        user_data = self.db[self.db["user_id"] == user_id]

        if user_data.empty:
            raise ValueError(f"No data found for user {user_id}")

        user_data = user_data.sort_values("timestamp")
        self.current_user_data = user_data.reset_index(drop=True)
        self.current_index = 0

        return self.current_user_data.iloc[self.current_index]


    def _process_data_to_state(self, data):
        heart_rate = float(data["heart_rate"]) / 200.0
        stress_score = float(data["stress_score"]) / 10.0
        voice_stress = float(data["voice_stress"]) / 10.0
        hour = float(data["hour"]) / 24.0
        weekday = float(data["weekday"]) / 7.0
        previous_feedback = float(data["feedback"])

        state_vector = np.array([
            heart_rate,
            stress_score,
            voice_stress,
            hour,
            weekday,
            previous_feedback
        ], dtype=np.float32)

        return state_vector


    def _get_next_state_and_reward_from_database(self, user_id, current_state, action):
        if self.current_index >= len(self.current_user_data):
            return {}, 0.0, True

        current_row = self.current_user_data.iloc[self.current_index]

        if action == current_row["remedy_id"]:
            reward = float(current_row["feedback"])
        else:
            reward = -0.5

        done = False

        if "stress_resolved_flag" in current_row:
            if current_row["stress_resolved_flag"] == 1:
                done = True

        self.current_index += 1

        if self.current_index >= len(self.current_user_data):
            done = True
            next_state_data = current_row
        else:
            next_state_data = self.current_user_data.iloc[self.current_index]

        return next_state_data, reward, done



def train_rl_model_weekly(database_connection, llm_model, rag_system, model_save_path):
    print("Starting weekly RL model training...")

    env = StressRemedyEnv(database_connection, llm_model, rag_system)

    try:
        model = PPO.load(model_save_path, env=env)
        print("Loaded previous RL model for continued training.")
    except FileNotFoundError:
        print("No previous model found. Initializing a new RL model.")
        model = PPO("MlpPolicy", env, verbose=1, device="cuda")

    total_timesteps = 10000

    model.learn(total_timesteps=total_timesteps, progress_bar=True)

    model.save(model_save_path)
    print(f"RL model trained and saved to {model_save_path}")


import schedule
import time

def run_weekly_training():
    print(f"[{time.ctime()}] Triggering weekly RL model training.")

    dummy_db_conn = None
    dummy_llm = None
    dummy_rag = None
    model_path = "./rl_model_personalized_remedy"

    train_rl_model_weekly(dummy_db_conn, dummy_llm, dummy_rag, model_path)


schedule.every().monday.at("03:00").do(run_weekly_training)
print("RL model training scheduled to run weekly.")

while True:
    schedule.run_pending()
    time.sleep(1)
