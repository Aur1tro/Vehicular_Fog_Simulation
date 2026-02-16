# Quick Start Guide

## Vehicular Fog Network - Dueling DDQN Implementation

This is a complete Python implementation of the paper:
**"Optimizing AoI in Mobility-based Vehicular Fog Networks: A Dueling-DDQN Approach"**

## 🚀 Getting Started (3 Steps)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt --break-system-packages
```

### Step 2: Run Quick Demo
```bash
python demo.py
```
This will:
- Train a Dueling DDQN agent for 100 episodes
- Generate network visualizations
- Show performance metrics
- Takes ~2-3 minutes

### Step 3: View Results
The demo generates several visualization files:
- `network_visualization.png` - Initial network state
- `network_final.png` - Trained network state
- `demo_results.png` - Training performance
- `dueling_ddqn_model.pth` - Trained model

---

## 📁 File Overview

| File | Description | Run Time |
|------|-------------|----------|
| `demo.py` | Quick demonstration | ~3 min |
| `vehicular_fog_dueling_ddqn.py` | Full training (500 episodes) | ~10 min |
| `compare_algorithms.py` | Compare all 4 algorithms | ~40 min |
| `verify_structure.py` | Verify code structure | <1 sec |

---

## 🎯 What This Implementation Does

### The Problem
In vehicular fog computing:
- Vehicles move constantly
- Communication with RSUs (Roadside Units) is unreliable
- Old information leads to poor decisions
- Need to minimize Age of Information (AoI)

### The Solution
Uses **Dueling Double Deep Q-Network (DDQN)** to:
1. Select which vehicles to include in fog network
2. Minimize AoI by choosing vehicles with fresh data
3. Maintain stable connectivity despite mobility

### Key Features
- ✅ Realistic vehicle mobility (Constant Speed Model)
- ✅ Multiple RSUs with limited coverage
- ✅ AoI calculation based on queuing theory
- ✅ 4 DRL algorithms for comparison
- ✅ Visualization of network and performance

---

## 📊 Expected Results

After training, you should see:

**Performance Improvements:**
- Initial AoI: ~0.06-0.08 seconds
- Final AoI: ~0.04-0.05 seconds
- Improvement: ~30-40%

**Algorithm Ranking (Best to Worst):**
1. **Dueling DDQN** ⭐ (Proposed method)
2. Dueling DQN
3. DDQN
4. DQN

---

## 🔧 Customization

### Modify Vehicle Count
```python
# In any script, change:
num_vehicles = 30  # Default
# to:
num_vehicles = 50  # More vehicles
```

### Change Training Duration
```python
num_episodes = 500  # Default
# to:
num_episodes = 1000  # Longer training
```

### Adjust Network Parameters
```python
# In vehicular_fog_dueling_ddqn.py
max_distance = 300      # RSU coverage (meters)
area_size = 500         # Simulation area
aoi_threshold = 0.08    # Maximum AoI (seconds)
```

---

## 📈 Understanding the Output

### Reward Graph
- **X-axis**: Training episode
- **Y-axis**: Reward value
- **Good**: Increasing trend, stabilizes at ~1.6-1.8
- **Bad**: Flat or decreasing

### AoI Graph
- **X-axis**: Training episode
- **Y-axis**: Age of Information (seconds)
- **Good**: Decreasing trend, stabilizes below 0.06
- **Bad**: Stays high or increases

### Network Visualization
- 🔺 Red triangles = RSUs (fixed)
- ⭕ Blue circles = Coverage areas
- 🟢 Green dots = Vehicles with good AoI
- 🔴 Red dots = Vehicles with high AoI
- → Arrows = Movement direction

---

## 🐛 Troubleshooting

### Error: "No module named 'torch'"
```bash
pip install torch --break-system-packages
```

### Error: "No module named 'matplotlib'"
```bash
pip install matplotlib --break-system-packages
```

### Training takes too long
Reduce episodes in the script:
```python
num_episodes = 100  # Instead of 500
```

### High AoI not improving
- Increase RSU capacity in code
- Add more RSUs
- Reduce vehicle count

---

## 📚 Next Steps

1. **Read the README.md** for detailed documentation
2. **Run the comparison** to see all algorithms:
   ```bash
   python compare_algorithms.py
   ```
3. **Modify parameters** to experiment with different scenarios
4. **Check the paper** for theoretical background

---

## 🎓 Paper Reference

```
Tadele, S. B., Kar, B., Wakgra, F. G., & Liyanage, M. (2025). 
Optimizing AoI in Mobility-based Vehicular Fog Networks: 
A Dueling-DDQN Approach. 
IEEE ICC 2025.
```

---

## ✨ Key Concepts

**Age of Information (AoI)**: Time since the most recent update was generated
- Lower AoI = Fresher information
- Critical for real-time systems

**Dueling Architecture**: Separates value of being in a state from value of actions
- V(s): How good is this state?
- A(s,a): How much better is this action than average?

**Double Q-Learning**: Prevents overestimating Q-values
- Uses two networks: one to select, one to evaluate

**Experience Replay**: Stores past experiences and replays them
- Breaks correlation in sequential data
- More stable learning

---

## 💡 Tips for Best Results

1. **Start with demo.py** - Quick and visual
2. **Monitor the graphs** - Should show clear improvement
3. **Run multiple times** - Results may vary slightly
4. **Adjust parameters** - Experiment to understand system
5. **Compare algorithms** - See why Dueling DDQN wins

---

## 🆘 Need Help?

Check these files:
- `README.md` - Complete documentation
- `verify_structure.py` - Verify installation
- Paper (uploaded) - Theoretical background

---

**Ready to start?** 
```bash
python demo.py
```

Let the training begin! 🚀
