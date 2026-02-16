import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
import matplotlib.pyplot as plt
import sys

# Import the base environment from the main file
from vehicular_fog_dueling_ddqn import VehicularFogEnvironment, ReplayBuffer

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)
random.seed(42)


class DQN(nn.Module):
    """Standard Deep Q-Network"""
    def __init__(self, state_size, action_size, hidden_size=256):
        super(DQN, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size)
        )
    
    def forward(self, state):
        return self.network(state)


class DuelingDQN(nn.Module):
    """Dueling DQN (without Double Q-learning)"""
    def __init__(self, state_size, action_size, hidden_size=256):
        super(DuelingDQN, self).__init__()
        
        self.feature_layer = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )
        
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, action_size)
        )
    
    def forward(self, state):
        features = self.feature_layer(state)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values


class DuelingDoubleDQN(nn.Module):
    """Dueling Double DQN"""
    def __init__(self, state_size, action_size, hidden_size=256):
        super(DuelingDoubleDQN, self).__init__()
        
        self.feature_layer = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )
        
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, action_size)
        )
    
    def forward(self, state):
        features = self.feature_layer(state)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values


class AgentBase:
    """Base agent class with common functionality"""
    def __init__(self, state_size, action_size, network_class, use_double=False, 
                 learning_rate=0.001, gamma=0.99, epsilon_start=1.0, 
                 epsilon_end=0.01, epsilon_decay=0.995):
        
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.use_double = use_double
        
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Networks
        self.online_network = network_class(state_size, action_size).to(self.device)
        self.target_network = network_class(state_size, action_size).to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(capacity=10000)
        
        self.batch_size = 64
        self.update_target_frequency = 10
        self.steps = 0
    
    def select_action(self, state):
        """Epsilon-greedy action selection"""
        if random.random() < self.epsilon:
            action = np.random.randint(0, 2, self.action_size)
        else:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.online_network(state_tensor)
            action = (q_values.cpu().numpy()[0] > q_values.mean().cpu().item()).astype(int)
        return action
    
    def train(self):
        """Train the agent"""
        if len(self.replay_buffer) < self.batch_size:
            return 0
        
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        current_q_values = self.online_network(states)
        current_q = current_q_values.mean(dim=1, keepdim=True)
        
        with torch.no_grad():
            if self.use_double:
                # Double Q-learning
                next_q_online = self.online_network(next_states)
                next_actions = next_q_online.argmax(dim=1, keepdim=True)
                next_q_target = self.target_network(next_states)
                next_q = next_q_target.gather(1, next_actions)
            else:
                # Standard Q-learning
                next_q_values = self.target_network(next_states)
                next_q = next_q_values.max(dim=1, keepdim=True)[0]
            
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        loss = F.mse_loss(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.steps += 1
        if self.steps % self.update_target_frequency == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())
        
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        return loss.item()
    
    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in replay buffer"""
        self.replay_buffer.push(state, action, reward, next_state, done)


def train_agent(agent_name, network_class, use_double=False, num_episodes=500, num_vehicles=30):
    """Train a specific agent"""
    print(f"\nTraining {agent_name}...")
    print("-" * 50)
    
    env = VehicularFogEnvironment(num_vehicles=num_vehicles)
    state_size = env.get_state_size()
    action_size = env.get_action_size()
    
    agent = AgentBase(state_size, action_size, network_class, use_double=use_double)
    
    episode_rewards = []
    episode_aois = []
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_aoi = []
        
        done = False
        steps = 0
        
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            
            agent.store_transition(state, action, reward, next_state, done)
            agent.train()
            
            episode_reward += reward
            episode_aoi.append(info['avg_aoi'])
            
            state = next_state
            steps += 1
            
            if steps >= 100:
                break
        
        episode_rewards.append(episode_reward / steps)
        episode_aois.append(np.mean(episode_aoi))
        
        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1}: Reward={episode_rewards[-1]:.4f}, AoI={episode_aois[-1]:.4f}")
    
    return episode_rewards, episode_aois


def compare_algorithms(num_episodes=500, num_vehicles=30):
    """Compare all four algorithms"""
    results = {}
    
    # 1. Standard DQN
    print("\n" + "=" * 50)
    print("1. Training Standard DQN")
    print("=" * 50)
    dqn_rewards, dqn_aois = train_agent("DQN", DQN, use_double=False, 
                                        num_episodes=num_episodes, num_vehicles=num_vehicles)
    results['DQN'] = {'rewards': dqn_rewards, 'aois': dqn_aois}
    
    # 2. DDQN (Double DQN)
    print("\n" + "=" * 50)
    print("2. Training DDQN (Double DQN)")
    print("=" * 50)
    ddqn_rewards, ddqn_aois = train_agent("DDQN", DQN, use_double=True, 
                                          num_episodes=num_episodes, num_vehicles=num_vehicles)
    results['DDQN'] = {'rewards': ddqn_rewards, 'aois': ddqn_aois}
    
    # 3. Dueling DQN (without Double)
    print("\n" + "=" * 50)
    print("3. Training Dueling DQN")
    print("=" * 50)
    dueling_rewards, dueling_aois = train_agent("Dueling DQN", DuelingDQN, use_double=False, 
                                                 num_episodes=num_episodes, num_vehicles=num_vehicles)
    results['Dueling DQN'] = {'rewards': dueling_rewards, 'aois': dueling_aois}
    
    # 4. Dueling DDQN (proposed method)
    print("\n" + "=" * 50)
    print("4. Training Dueling DDQN (Proposed)")
    print("=" * 50)
    dueling_ddqn_rewards, dueling_ddqn_aois = train_agent("Dueling DDQN", DuelingDoubleDQN, use_double=True, 
                                                           num_episodes=num_episodes, num_vehicles=num_vehicles)
    results['Dueling DDQN'] = {'rewards': dueling_ddqn_rewards, 'aois': dueling_ddqn_aois}
    
    return results


def plot_comparison(results, num_vehicles_range=[10, 20, 30, 40, 50]):
    """Plot comparison of all algorithms"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = {'DQN': 'red', 'DDQN': 'orange', 'Dueling DQN': 'blue', 'Dueling DDQN': 'green'}
    
    # Plot rewards
    for name, data in results.items():
        window_size = 20
        smoothed_rewards = np.convolve(data['rewards'], np.ones(window_size)/window_size, mode='valid')
        axes[0].plot(smoothed_rewards, label=name, color=colors[name], linewidth=2)
    
    axes[0].set_title('Average Reward Convergence', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Episode', fontsize=11)
    axes[0].set_ylabel('Average Reward', fontsize=11)
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    
    # Plot AoI
    for name, data in results.items():
        window_size = 20
        smoothed_aois = np.convolve(data['aois'], np.ones(window_size)/window_size, mode='valid')
        axes[1].plot(smoothed_aois, label=name, color=colors[name], linewidth=2)
    
    axes[1].set_title('Average AoI Convergence', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Episode', fontsize=11)
    axes[1].set_ylabel('Average AoI (seconds)', fontsize=11)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/claude/algorithm_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\nComparison plot saved to 'algorithm_comparison.png'")


def plot_aoi_vs_vehicles():
    """Plot AoI vs number of vehicles for different algorithms"""
    vehicle_counts = [10, 20, 30, 40, 50]
    results_by_vehicles = {alg: [] for alg in ['DQN', 'DDQN', 'Dueling DQN', 'Dueling DDQN']}
    
    print("\n" + "=" * 50)
    print("Testing with different numbers of vehicles")
    print("=" * 50)
    
    for num_vehicles in vehicle_counts:
        print(f"\nTesting with {num_vehicles} vehicles...")
        
        # Quick training for each algorithm
        for alg_name, (network_class, use_double) in [
            ('DQN', (DQN, False)),
            ('DDQN', (DQN, True)),
            ('Dueling DQN', (DuelingDQN, False)),
            ('Dueling DDQN', (DuelingDoubleDQN, True))
        ]:
            _, aois = train_agent(alg_name, network_class, use_double=use_double, 
                                 num_episodes=200, num_vehicles=num_vehicles)
            # Take average of last 50 episodes
            avg_aoi = np.mean(aois[-50:])
            results_by_vehicles[alg_name].append(avg_aoi)
            print(f"  {alg_name}: AoI = {avg_aoi:.4f}")
    
    # Plot results
    plt.figure(figsize=(10, 6))
    colors = {'DQN': 'red', 'DDQN': 'orange', 'Dueling DQN': 'blue', 'Dueling DDQN': 'green'}
    markers = {'DQN': 'o', 'DDQN': 's', 'Dueling DQN': '^', 'Dueling DDQN': 'D'}
    
    for alg_name, aois in results_by_vehicles.items():
        plt.plot(vehicle_counts, aois, marker=markers[alg_name], label=alg_name, 
                color=colors[alg_name], linewidth=2, markersize=8)
    
    plt.title('Average AoI vs Number of Vehicles', fontsize=12, fontweight='bold')
    plt.xlabel('Number of Vehicles', fontsize=11)
    plt.ylabel('Average AoI (seconds)', fontsize=11)
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('/home/claude/aoi_vs_vehicles.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\nAoI vs Vehicles plot saved to 'aoi_vs_vehicles.png'")
    
    return results_by_vehicles


def print_summary(results):
    """Print summary statistics"""
    print("\n" + "=" * 50)
    print("FINAL RESULTS SUMMARY")
    print("=" * 50)
    print()
    
    for name, data in results.items():
        final_reward = np.mean(data['rewards'][-50:])
        final_aoi = np.mean(data['aois'][-50:])
        print(f"{name}:")
        print(f"  Final Average Reward: {final_reward:.4f}")
        print(f"  Final Average AoI: {final_aoi:.4f}")
        print()
    
    # Find best algorithm
    best_reward = max(results.items(), key=lambda x: np.mean(x[1]['rewards'][-50:]))
    best_aoi = min(results.items(), key=lambda x: np.mean(x[1]['aois'][-50:]))
    
    print(f"Best Reward: {best_reward[0]} ({np.mean(best_reward[1]['rewards'][-50:]):.4f})")
    print(f"Best AoI: {best_aoi[0]} ({np.mean(best_aoi[1]['aois'][-50:]):.4f})")


if __name__ == "__main__":
    print("=" * 50)
    print("VEHICULAR FOG NETWORK - ALGORITHM COMPARISON")
    print("Comparing: DQN, DDQN, Dueling DQN, Dueling DDQN")
    print("=" * 50)
    
    # Run main comparison
    results = compare_algorithms(num_episodes=500, num_vehicles=30)
    
    # Plot convergence comparison
    plot_comparison(results)
    
    # Print summary
    print_summary(results)
    
    # Test with different vehicle counts
    print("\n\nTesting scalability with different vehicle counts...")
    vehicles_results = plot_aoi_vs_vehicles()
    
    print("\n" + "=" * 50)
    print("All comparisons completed!")
    print("=" * 50)
