# Autonomous Rocket Landing with Proximal Policy Optimization (PPO)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0081A5?style=for-the-badge&logo=openai&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-1E88E5?style=for-the-badge&logo=pytorch&logoColor=white)
![Box2D](https://img.shields.io/badge/Box2D_Physics-4A5568?style=for-the-badge&logo=physics&logoColor=white)
![Pygame](https://img.shields.io/badge/Pygame_60FPS-00C853?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

[![Read Research Preprint](https://img.shields.io/badge/Research_Preprint-Read_PDF-B31B1B?style=flat-square&logo=adobeacrobatreader&logoColor=white)](research/research%20paper%20lunar.pdf) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24671467.svg)](https://doi.org/10.5281/zenodo.24671467)
![Benchmark Score](https://img.shields.io/badge/Nominal_Score-264.8_%2F_200-00E676?style=flat-square)
![Success Rate](https://img.shields.io/badge/Calm_Success_Rate-99.0%25-00B0FF?style=flat-square)
![Controlled Trials](https://img.shields.io/badge/Evaluation_Episodes-1%2C000-FFAB00?style=flat-square)

An autonomous vertical-landing guidance and control system trained from scratch using **Reinforcement Learning**, paired with a **1,000-episode controlled sim-to-real crosswind robustness study**. Operating without pre-programmed flight equations or labeled trajectories, the nominal agent achieves a **99.0% safe landing rate** (`264.8 ± 24.0` mean return) in calm conditions and is benchmarked across five crosswind intensities ($W \in \{0, 5, 10, 15, 20\}$) against a Domain-Randomized policy.

> **Research Preprint (IEEE Format):** [*Zero-Shot Crosswind Degradation and From-Scratch Domain Randomization Trade-Offs in PPO-Based Autonomous Vertical Rocket Landing* (PDF)](research/research%20paper%20lunar.pdf) — Sagar Aryal (Uniglobe SS College, Kathmandu, Nepal)

---

## Research Study: Crosswind Robustness & Domain Randomization (`N = 1,000` Trials)

To evaluate out-of-distribution generalization beyond single rollouts, I benchmarked the **Nominal Baseline PPO** (`enable_wind=False`) against a **From-Scratch Domain-Randomized PPO** (`enable_wind=True`, `wind_power=15.0`) across five crosswind intensities ($W \in \{0.0, 5.0, 10.0, 15.0, 20.0\}$, $N=100$ paired seeds per condition):

![Crosswind Robustness Study](research/testwithdrag.png)

| Wind ($W$) | Policy Regime | Return ($\mu \pm \sigma$) | Safe Landing Rate ($\ge 200$) | Lateral Pad Error ($\Vert{}x\Vert{}$) | Main Engine Burns |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0.0** | **Nominal Baseline** | **`264.8 ± 24.0`** | **`99.0%`** | **`0.043`** | **`137.6`** |
| 0.0 | Domain-Randomized | `91.0 ± 94.8` | `4.0%` | `0.233` | `271.7` |
| **5.0** | **Nominal Baseline** | **`246.1 ± 57.9`** | **`92.0%`** | **`0.082`** | **`132.8`** |
| 5.0 | Domain-Randomized | `95.7 ± 92.6` | `8.0%` | `0.255` | `256.8` |
| **10.0** | **Nominal Baseline** | **`210.7 ± 92.6`** | **`81.0%`** | **`0.126`** | **`133.6`** |
| 10.0 | Domain-Randomized | `86.9 ± 96.9` | `10.0%` | `0.263` | `253.4` |
| **15.0** | **Nominal Baseline** | **`152.4 ± 150.1`** | **`63.0%`** | **`0.199`** | **`133.0`** |
| 15.0 | Domain-Randomized | `71.5 ± 106.0` | `7.0%` | `0.300` | `249.9` |
| **20.0** | **Nominal Baseline** | **`113.2 ± 157.9`** | **`45.0%`** | **`0.268`** | **`133.1`** |
| 20.0 | Domain-Randomized | `25.9 ± 118.7` | `5.0%` | `0.336` | `242.6` |

### Key Scientific Findings
1. **Zero-Shot Lateral Drift Collapse:** Without wind observations, the Nominal Baseline maintains invariant propellant usage (`~133–138` main burns) across all wind speeds, causing lateral touchdown error to expand **6.23×** (`0.043` $\rightarrow$ `0.268`) and cutting safe landing rates from **99.0%** to **45.0%** at $W=20.0$.
2. **The From-Scratch Domain Randomization Fuel Trap:** Training PPO from scratch under heavy stochastic crosswinds ($W=15.0$) within a $10^6$-step budget induces risk-averse hovering—nearly doubling main-engine fuel burns (`271.7` vs. `137.6`, a **1.97×** increase) and capping high-precision landing rates at `≤ 10.0%`.

The compiled PDF preprint (`research/research paper lunar.pdf`), LaTeX source (`research/paper.tex`), experiment notebook (`Lunar-lander.ipynb`), and trained baseline weights (`ppo_lunar_lander.zip`) are included for full reproducibility.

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
| **Statistical Analysis** | **NumPy, Pandas, Matplotlib** | Logs episodic convergence and executes 1,000-episode paired crosswind evaluation benchmarks. |
| **Publication & Compute** | **Google Colab & LaTeX (IEEEtran)** | Executes vectorized training on CPU and compiles reproducible research outputs. |

---

## Key Engineering Highlights

### 1. Eliminating "Reward Hacking"
During early training experiments, granting positive per-step survival rewards caused **reward hacking**: the policy learned to pulse its main engine just enough to hover motionless above the terrain until the episode frame limit, farming points without risking a landing.
* **Solution:** Wrapped the environment with custom reward shaping that penalizes elapsed time and excessive thruster fuel usage, forcing the agent to commit to a decisive, fuel-efficient descent trajectory.

### 2. Custom 60 FPS Box2D Telemetry Renderer
To evaluate physical flight stability rather than relying solely on scalar reward numbers, I built a custom **Pygame rendering pipeline** that reads raw Box2D rigid-body states (`env.unwrapped`) at 60 FPS to render live flight telemetry HUD metrics, particle exhaust plumes, and real-time leg-contact states.

---

## Training Convergence Curve

![Training Convergence Curve](test.png)

---

## Quickstart

1. **Open in Google Colab:** Click `Lunar-lander.ipynb` in the repository and select **Open in Colab** to reproduce both model training and the 1,000-episode crosswind benchmark.
2. **Or run locally:**
   ```bash
   pip install "gymnasium[box2d]" stable-baselines3[extra] pygame imageio matplotlib pandas
