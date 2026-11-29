# Autonomous Rocket Landing with Proximal Policy Optimization (PPO)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0081A5?style=for-the-badge&logo=openai&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-1E88E5?style=for-the-badge&logo=pytorch&logoColor=white)
![Box2D](https://img.shields.io/badge/Box2D_Physics-4A5568?style=for-the-badge&logo=physics&logoColor=white)
![Pygame](https://img.shields.io/badge/Pygame_60FPS-00C853?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

![Benchmark Score](https://img.shields.io/badge/Nominal_Score-247.7_%2F_200-00E676?style=flat-square)
![Wind Recovery](https://img.shields.io/badge/Wind_Stress--Test-263.3_%2F_200-00B0FF?style=flat-square)
![Training Steps](https://img.shields.io/badge/Timesteps-1%2C000%2C000-FFAB00?style=flat-square)

An autonomous vertical-landing guidance and control system trained from scratch using **Reinforcement Learning**. Operating without pre-programmed flight equations or labeled training trajectories, the agent learns to stabilize pitch, regulate descent velocity, and touch down centered on a lunar landing pad—achieving a nominal landing score of **247.7** and recovering from unseen crosswind disturbances with a score of **263.3** (surpassing the 200-point solved benchmark).

---

## Flight Progression & Demonstrations

### 1. Custom 60 FPS Telemetry Landing (`Score: 247.7`)
The trained PPO policy enters at ~142.8 m altitude, arrests its `-4.85 m/s` vertical descent, aligns hull tilt to `0.2°`, and settles cleanly between the landing flags—visualized with a custom Pygame physics HUD and particle exhaust renderer.

https://github.com/user-attachments/assets/fcb337af-747e-41b7-98da-7f5a4772e0ff

### 2. Out-of-Distribution Crosswind Recovery (`Score: 263.3`)
Stress-tested under `enable_wind=True` (`wind_power=15.0`) without prior wind training, the agent recovers from a `-10.4°` crosswind tilt and `5.45 m/s` lateral drift near touchdown to stabilize upright on the pad.

https://github.com/user-attachments/assets/ec47ce70-d4eb-4ee5-806a-b348926a0dea

### 3. Standard Box2D Environment Landing (After 1M Steps)
Raw Gymnasium Box2D simulation render showing the trained policy executing a controlled vertical descent and two-leg touchdown.

https://github.com/user-attachments/assets/9c323b0a-d2cc-4bba-83df-dd83b529f3e9

### 4. Untrained Random Baseline (Before Training)
Initial policy executing random thruster actions prior to reinforcement learning optimization, resulting in uncontrolled angular spin and terrain impact.

https://github.com/user-attachments/assets/b909912f-9c55-4cfd-b40e-3ab00b1677ee

---

## Tech Stack & Tools Used

| Category | Technology | Role in Project |
| :--- | :--- | :--- |
| **Deep Learning** | **PyTorch** | Powers the Actor-Critic neural network (`64 × 64` MLP) and policy gradient backpropagation. |
| **RL Algorithm** | **Stable-Baselines3 (PPO)** | Implements Proximal Policy Optimization with clipped surrogate objectives across 8 parallel environments. |
| **Simulation & Physics** | **Gymnasium & Box2D** | Simulates 2D rigid-body rocket dynamics, gravity, thruster impulses, wind gusts, and terrain collisions (`LunarLander-v3`). |
| **Telemetry Rendering** | **Pygame & ImageIO** | Extracts raw Box2D coordinates at 60 FPS to render particle exhaust physics, leg contact states, and live flight HUD telemetry. |
| **Data & Visualization** | **NumPy, Pandas, Matplotlib** | Logs episodic returns across 1,000,000 timesteps and plots rolling convergence curves. |
| **Cloud Compute** | **Google Colab (CPU)** | Runs vectorized multi-environment training (`n_envs=8`) without requiring a dedicated local GPU. |

---

## System Architecture

* **Observation Space (8 Continuous Sensors):** Horizontal/vertical coordinates $(x, y)$, linear velocities $(v_x, v_y)$, hull tilt angle $(\theta)$, angular spin $(\omega)$, and binary left/right landing-leg ground contact indicators.
* **Action Space (4 Discrete Actuators):** Coast (no-op), fire left RCS thruster, fire main downward engine, or fire right RCS thruster at 50 Hz.
* **Neural Network Policy:** Actor-Critic Multi-Layer Perceptron (`64 × 64` hidden layers) trained via Proximal Policy Optimization (`gamma=0.999`, `gae_lambda=0.98`, `ent_coef=0.01`) across `n_envs=8` parallel environments for 1,000,000 timesteps.

---

## Key Engineering Highlights

### 1. Eliminating "Reward Hacking"
During early training experiments, granting positive per-step survival rewards caused **reward hacking**: the policy learned to pulse its main engine just enough to hover motionless above the terrain until the episode frame limit, farming points without risking a landing.
* **Solution:** Wrapped the environment with custom reward shaping that penalizes elapsed time and excessive thruster fuel usage, forcing the agent to commit to a decisive, fuel-efficient descent trajectory.

### 2. Custom 60 FPS Box2D Telemetry Renderer
To evaluate physical flight stability rather than relying solely on scalar reward numbers, I built a custom **Pygame rendering pipeline** that reads raw Box2D rigid-body states (`env.unwrapped`) at 60 FPS to render:
* Live flight telemetry HUD (altitude, vertical/horizontal velocity, tilt angle, and cumulative score).
* Particle exhaust plumes for main and side RCS thrusters, plus real-time leg-contact confirmation.

---

## Training Convergence & Evaluation

![Training Convergence Curve](test.png)

| Evaluation Metric | Untrained Random Policy | Trained PPO Policy |
| :--- | :---: | :---: |
| **Mean Episode Return** | `-154.2` | **`238.4`** |
| **Nominal Landing Score** | `-42.0` | **`247.7`** |
| **Wind Stress-Test Score** | `-189.5` | **`263.3`** |
| **Final Touchdown Tilt** | `> 45.0°` (Crash) | **`0.2°`** (Upright) |

---

## Quickstart

1. **Open in Google Colab:** Click `lunar_lander_ppo.ipynb` in the repository and select **Open in Colab** (CPU runtime trains 1M steps in ~10 minutes).
2. **Or run locally:**
   ```bash
   pip install "gymnasium[box2d]" stable-baselines3[extra] pygame imageio matplotlib pandas
