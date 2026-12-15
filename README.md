# Multi-Agent Warehouse Coordination using MAPPO

This project implements a Multi-Agent Reinforcement Learning (MARL) system to coordinate multiple robots in a grid-based warehouse environment. Using the **MAPPO (Multi-Agent Proximal Policy Optimization)** algorithm, agents learn to navigate around obstacles and reach their goals while avoiding collisions.

## 🏗️ Architecture

- **Algorithm**: MAPPO (Centralized Training, Decentralized Execution).
- **Environment**: Custom `WarehouseEnv` with configurable grid sizes and agent counts.
- **Curriculum Learning**: Training progresses through three stages:
  1. **Stage 1**: 10x10 grid, 2 agents.
  2. **Stage 2**: 15x15 grid, 4 agents.
  3. **Stage 3**: 20x20 grid, 6 agents.
- **Neural Networks**: 3-layer MLP for both Actor and Critic with LayerNorm and Orthogonal Initialization.

## 📁 Project Structure

- `notebook/`: Contains the main implementation and results.
  - `warehouse_rl_notebook.ipynb`: Core logic, training, and evaluation.
  - `visualize/`: Simulation GIFs of trained agents.
- `warehouse_rl/`: Runtime artifacts (logs and checkpoints - excluded from git).

## 📊 Training Results

The model employs a dense reward function and curriculum learning to handle the complexity of multi-agent coordination. Below are simulated behaviors from the curriculum stages:

### Stage 1: 10x10 Grid (2 Agents)
![Simulation Stage 1](notebook/visualize/simulation_stage_1.gif)

### Stage 2: 15x15 Grid (4 Agents)
![Simulation Stage 2](notebook/visualize/simulation_stage_2.gif)

### Stage 3: 20x20 Grid (6 Agents)
![Simulation Stage 3](notebook/visualize/simulation_stage_3.gif)

## 🚀 Getting Started

1. **Prerequisites**: Python 3.8+, PyTorch, NumPy, Matplotlib.
2. **Setup**:
   ```bash
   pip install torch numpy matplotlib
   ```
3. **Run**: Open `notebook/warehouse_rl_notebook.ipynb` and run the cells to view the training process or evaluate existing checkpoints.

## 🛠️ Key Features

- **CTDE**: Centralized value function for stable training.
- **GAE**: Generalized Advantage Estimation for variance reduction.
- **Entropy Scheduling**: Controlled exploration decay.
- **Reward Normalization**: Real-time mean/std scaling for training stability.
