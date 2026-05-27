# =====================================================
# PID Parameter Tuning under Noisy (Off-road) Conditions with SB3 (PPO)
# =====================================================

import gym
import numpy as np
from gym import spaces

import matplotlib
matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt

from stable_baselines3 import PPO

# =====================================================
# 1. Process Environment (Noisy / Off-road)
# =====================================================
class PIDTuningEnv(gym.Env):
    """
    Simulated first-order noisy process:
        y_dot = -a*(y-y0) + b*u + noise
    Action: [Kp, Ki, Kd] for PID controller
    Observation: [error, integral_error, derivative_error, last_output]
    """
    def __init__(self):
        super().__init__()

        self.dt = 0.1
        self.max_steps = 100

        # Process parameters
        self.a = 0.5  # decay rate
        self.b = 2.0  # control gain
        self.y0 = 1.0  # setpoint

        # Noise parameters (simulate off-road / disturbances)
        self.noise_std = 0.05

        # PID limits
        self.Kp_limit = (0, 10)
        self.Ki_limit = (0, 5)
        self.Kd_limit = (0, 2)

        # Observation: error, integral_error, derivative_error, last_control
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
        )

        # Action: PID gains (Kp, Ki, Kd)
        self.action_space = spaces.Box(
            low=np.array([self.Kp_limit[0], self.Ki_limit[0], self.Kd_limit[0]]),
            high=np.array([self.Kp_limit[1], self.Ki_limit[1], self.Kd_limit[1]]),
            dtype=np.float32
        )

        self.reset()

    def reset(self):
        self.y = 0.0
        self.integral_error = 0.0
        self.prev_error = self.y0 - self.y
        self.last_u = 0.0
        self.step_count = 0
        return self._get_obs()

    def step(self, action):
        # Clip PID gains
        Kp, Ki, Kd = np.clip(action,
                             [self.Kp_limit[0], self.Ki_limit[0], self.Kd_limit[0]],
                             [self.Kp_limit[1], self.Ki_limit[1], self.Kd_limit[1]])

        # PID calculation
        error = self.y0 - self.y
        self.integral_error += error * self.dt
        derivative_error = (error - self.prev_error) / self.dt
        u = Kp*error + Ki*self.integral_error + Kd*derivative_error

        # Add actuator noise to simulate off-road disturbance
        u += np.random.randn() * 0.02

        self.last_u = u

        # Simulate noisy process
        noise = np.random.randn() * self.noise_std
        dy = -self.a*(self.y - 0) + self.b*u + noise
        self.y += dy * self.dt

        # Reward: minimize squared error, penalize large control
        reward = - (error**2 + 0.01*u**2)

        self.prev_error = error
        self.step_count += 1
        done = self.step_count >= self.max_steps

        return self._get_obs(), reward, done, {}

    def _get_obs(self):
        error = self.y0 - self.y
        derivative_error = (error - self.prev_error)/self.dt
        return np.array([error, self.integral_error, derivative_error, self.last_u], dtype=np.float32)


# =====================================================
# 2. Train PPO
# =====================================================
def train():
    env = PIDTuningEnv()

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        gamma=0.99,
        n_steps=128,
        batch_size=32,
        verbose=1
    )

    model.learn(total_timesteps=50_000)
    model.save("ppo_pid_tuning_offroad")

    return env, model


# =====================================================
# 3. Evaluate & Save Figure
# =====================================================
def evaluate(env, model, filename="pid_tuning_offroad.png"):
    obs = env.reset()
    y_log, u_log, error_log = [], [], []

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _ = env.step(action)

        y_log.append(env.y)
        u_log.append(env.last_u)
        error_log.append(env.y0 - env.y)

    plt.figure(figsize=(10,5))
    plt.plot(y_log, label="Process Output y")
    plt.plot(error_log, label="Error")
    plt.plot(u_log, label="Control u")
    plt.xlabel("Time step")
    plt.ylabel("Value")
    plt.title("PID Tuning under Noisy / Off-road Conditions (RL)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()

    print(f"Saved {filename}")


# =====================================================
# 4. Main
# =====================================================
if __name__ == "__main__":
    env, model = train()
    evaluate(env, model)
