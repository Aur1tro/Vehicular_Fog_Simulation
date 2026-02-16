import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
random.seed(42)

class VehicularFogEnvironment:
    """
    Vehicular Fog Network Environment simulating vehicles and RSUs
    """
    def __init__(self, num_vehicles=30, num_rsus=3, max_distance=300, area_size=500):
        self.num_vehicles = num_vehicles
        self.num_rsus = num_rsus
        self.max_distance = max_distance  # Maximum coverage distance of RSU
        self.area_size = area_size  # Size of the simulation area
        
        # Vehicle parameters
        self.vehicle_positions = np.zeros((num_vehicles, 2))  # (x, y) positions
        self.vehicle_velocities = np.zeros((num_vehicles, 2))  # velocity components
        self.vehicle_speeds = np.random.uniform(10, 30, num_vehicles)  # m/s
        self.vehicle_directions = np.random.uniform(0, 2*np.pi, num_vehicles)  # radians
        
        # RSU parameters (fixed positions)
        self.rsu_positions = np.array([
            [250, 250],
            [100, 400],
            [400, 100]
        ])[:num_rsus]
        
        # Computational capacities
        self.rsu_capacity = np.random.uniform(50, 100, num_rsus)  # Computing capacity
        self.vehicle_capacity = np.random.uniform(10, 30, num_vehicles)
        
        # Packet arrival rates (λ^h_i,j)
        self.packet_arrival_rates = np.random.uniform(5, 20, num_vehicles)
        
        # Error rate
        self.error_rate = 0.01
        
        # AoI threshold
        self.aoi_threshold = 0.08
        
        # Current AoI values
        self.current_aoi = np.zeros(num_vehicles)
        
        # Time step
        self.time_step = 0
        self.dt = 0.1  # Time increment in seconds
        
        self.reset()
    
    def reset(self):
        """Reset the environment to initial state"""
        # Initialize vehicle positions randomly
        self.vehicle_positions = np.random.uniform(0, self.area_size, (self.num_vehicles, 2))
        
        # Initialize velocities based on speed and direction
        self.vehicle_speeds = np.random.uniform(10, 30, self.num_vehicles)
        self.vehicle_directions = np.random.uniform(0, 2*np.pi, self.num_vehicles)
        
        for i in range(self.num_vehicles):
            self.vehicle_velocities[i, 0] = self.vehicle_speeds[i] * np.cos(self.vehicle_directions[i])
            self.vehicle_velocities[i, 1] = self.vehicle_speeds[i] * np.sin(self.vehicle_directions[i])
        
        # Reset AoI
        self.current_aoi = np.random.uniform(0.02, 0.05, self.num_vehicles)
        
        # Reset packet arrival rates
        self.packet_arrival_rates = np.random.uniform(5, 20, self.num_vehicles)
        
        self.time_step = 0
        
        return self._get_state()
    
    def _get_state(self):
        """Get the current state of the system"""
        # State consists of: packet arrival rates, capacities, and AoI values
        state = np.concatenate([
            self.packet_arrival_rates / 100.0,  # Normalize
            self.rsu_capacity / 100.0,
            self.vehicle_capacity / 100.0,
            self.current_aoi / 0.1
        ])
        return state
    
    def _calculate_distance(self, vehicle_idx, rsu_idx):
        """Calculate Euclidean distance between vehicle and RSU"""
        vehicle_pos = self.vehicle_positions[vehicle_idx]
        rsu_pos = self.rsu_positions[rsu_idx]
        distance = np.sqrt(np.sum((vehicle_pos - rsu_pos)**2))
        return distance
    
    def _check_eligible_vehicles(self, rsu_idx):
        """Check which vehicles are within coverage area of RSU"""
        eligible = []
        for i in range(self.num_vehicles):
            distance = self._calculate_distance(i, rsu_idx)
            if distance <= self.max_distance:
                eligible.append(i)
        return eligible
    
    def _calculate_aoi(self, vehicle_idx, rsu_idx):
        """
        Calculate Age of Information using the formula from the paper (Equation 14)
        Δ_i,h = 1/((1-ε)λ^h_i,j) + 1/((1-ε)μ^r_j) + (λ^h_i,j/(μ^r_j(λ^h_i,j + μ^r_j)))
        """
        lambda_ij = self.packet_arrival_rates[vehicle_idx]
        mu_rj = self.rsu_capacity[rsu_idx]
        epsilon = self.error_rate
        
        # Avoid division by zero
        if lambda_ij >= mu_rj:
            return 1.0  # High AoI if system is overloaded
        
        term1 = 1.0 / ((1 - epsilon) * lambda_ij)
        term2 = 1.0 / ((1 - epsilon) * mu_rj)
        term3 = lambda_ij / (mu_rj * (lambda_ij + mu_rj))
        
        aoi = term1 + term2 + term3
        
        return aoi
    
    def _update_vehicle_positions(self):
        """Update vehicle positions using Constant Speed Mobility (CSM) model"""
        # Update positions: x(t) = v0 * Δt * cos(θ0), y(t) = v0 * Δt * sin(θ0)
        self.vehicle_positions[:, 0] += self.vehicle_velocities[:, 0] * self.dt
        self.vehicle_positions[:, 1] += self.vehicle_velocities[:, 1] * self.dt
        
        # Boundary handling - wrap around or bounce
        for i in range(self.num_vehicles):
            # Wrap around boundaries
            if self.vehicle_positions[i, 0] < 0 or self.vehicle_positions[i, 0] > self.area_size:
                self.vehicle_directions[i] = np.pi - self.vehicle_directions[i]
                self.vehicle_velocities[i, 0] = self.vehicle_speeds[i] * np.cos(self.vehicle_directions[i])
                self.vehicle_positions[i, 0] = np.clip(self.vehicle_positions[i, 0], 0, self.area_size)
            
            if self.vehicle_positions[i, 1] < 0 or self.vehicle_positions[i, 1] > self.area_size:
                self.vehicle_directions[i] = -self.vehicle_directions[i]
                self.vehicle_velocities[i, 1] = self.vehicle_speeds[i] * np.sin(self.vehicle_directions[i])
                self.vehicle_positions[i, 1] = np.clip(self.vehicle_positions[i, 1], 0, self.area_size)
    
    def step(self, action):
        """
        Execute action in the environment
        action: binary array indicating which vehicles to include in fog formation
        """
        # Update vehicle positions
        self._update_vehicle_positions()
        
        # Calculate AoI for all vehicles based on their assigned RSU
        total_aoi = 0
        num_selected = 0
        
        for rsu_idx in range(self.num_rsus):
            eligible_vehicles = self._check_eligible_vehicles(rsu_idx)
            
            for vehicle_idx in eligible_vehicles:
                if action[vehicle_idx] == 1:  # If vehicle is selected for fog formation
                    aoi = self._calculate_aoi(vehicle_idx, rsu_idx)
                    self.current_aoi[vehicle_idx] = aoi
                    total_aoi += aoi
                    num_selected += 1
                else:
                    # AoI increases if not updated
                    self.current_aoi[vehicle_idx] += self.dt * 0.1
        
        # Calculate average AoI
        avg_aoi = total_aoi / max(num_selected, 1)
        
        # Reward is inverse of AoI (as per paper Equation 20)
        reward = 1.0 / (avg_aoi + 1e-6)
        
        # Check if episode is done (based on time or performance)
        self.time_step += 1
        done = self.time_step >= 1000  # Maximum steps per episode
        
        next_state = self._get_state()
        
        # Additional info
        info = {
            'avg_aoi': avg_aoi,
            'num_selected': num_selected,
            'eligible_vehicles': sum([len(self._check_eligible_vehicles(r)) for r in range(self.num_rsus)])
        }
        
        return next_state, reward, done, info
    
    def get_state_size(self):
        """Return the size of the state space"""
        return len(self._get_state())
    
    def get_action_size(self):
        """Return the size of the action space"""
        return self.num_vehicles


class DuelingDQN(nn.Module):
    """
    Dueling DQN Network Architecture
    Separates state value V(s) and advantage A(s,a) streams
    """
    def __init__(self, state_size, action_size, hidden_size=256):
        super(DuelingDQN, self).__init__()
        
        # Shared feature extraction layers
        self.feature_layer = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )
        
        # Value stream V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        # Advantage stream A(s,a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, action_size)
        )
    
    def forward(self, state):
        """
        Forward pass implementing Dueling architecture
        Q(s,a) = V(s) + (A(s,a) - mean(A(s,a')))
        """
        features = self.feature_layer(state)
        
        # Compute value and advantage
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        
        # Combine using dueling formula (Equation 21 from paper)
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        
        return q_values


class ReplayBuffer:
    """Experience Replay Buffer"""
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Store transition in buffer"""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """Sample a batch of transitions"""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (np.array(states), np.array(actions), np.array(rewards), 
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)


class DuelingDDQNAgent:
    """
    Dueling Double DQN Agent for Vehicular Fog Optimization
    """
    def __init__(self, state_size, action_size, learning_rate=0.001, gamma=0.99, 
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995):
        
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma  # Discount factor
        
        # Epsilon-greedy parameters
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Online and target networks
        self.online_network = DuelingDQN(state_size, action_size).to(self.device)
        self.target_network = DuelingDQN(state_size, action_size).to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=10000)
        
        # Training parameters
        self.batch_size = 64
        self.update_target_frequency = 10
        self.steps = 0
    
    def select_action(self, state):
        """
        Select action using epsilon-greedy policy
        Returns binary action vector for all vehicles
        """
        if random.random() < self.epsilon:
            # Random action: randomly select vehicles
            action = np.random.randint(0, 2, self.action_size)
        else:
            # Greedy action based on Q-values
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.online_network(state_tensor)
            
            # Convert Q-values to binary actions (select top vehicles)
            action = (q_values.cpu().numpy()[0] > q_values.mean().cpu().item()).astype(int)
        
        return action
    
    def train(self):
        """Train the agent using experience replay"""
        if len(self.replay_buffer) < self.batch_size:
            return 0
        
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        # Compute current Q values
        current_q_values = self.online_network(states)
        
        # For simplicity, we'll use the mean Q-value as the action value
        current_q = current_q_values.mean(dim=1, keepdim=True)
        
        # Compute target Q values using Double DQN (Equation 22 from paper)
        with torch.no_grad():
            # Select action using online network
            next_q_online = self.online_network(next_states)
            next_actions = next_q_online.argmax(dim=1, keepdim=True)
            
            # Evaluate action using target network
            next_q_target = self.target_network(next_states)
            next_q = next_q_target.gather(1, next_actions)
            
            # Compute target
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        # Compute loss (Equation 23 from paper)
        loss = F.mse_loss(current_q, target_q)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network periodically
        self.steps += 1
        if self.steps % self.update_target_frequency == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        return loss.item()
    
    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in replay buffer"""
        self.replay_buffer.push(state, action, reward, next_state, done)


def train_dueling_ddqn(num_episodes=1000, num_vehicles=30):
    """
    Main training loop for Dueling DDQN
    """
    # Create environment
    env = VehicularFogEnvironment(num_vehicles=num_vehicles)
    
    # Create agent
    state_size = env.get_state_size()
    action_size = env.get_action_size()
    agent = DuelingDDQNAgent(state_size, action_size)
    
    # Training metrics
    episode_rewards = []
    episode_aois = []
    episode_losses = []
    
    print(f"Starting Dueling DDQN training...")
    print(f"State size: {state_size}, Action size: {action_size}")
    print(f"Number of vehicles: {num_vehicles}")
    print("-" * 50)
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_loss = 0
        episode_aoi = []
        
        done = False
        steps = 0
        
        while not done:
            # Select action
            action = agent.select_action(state)
            
            # Take step in environment
            next_state, reward, done, info = env.step(action)
            
            # Store transition
            agent.store_transition(state, action, reward, next_state, done)
            
            # Train agent
            loss = agent.train()
            
            # Update metrics
            episode_reward += reward
            episode_loss += loss
            episode_aoi.append(info['avg_aoi'])
            
            state = next_state
            steps += 1
            
            if steps >= 100:  # Limit steps per episode
                break
        
        # Record episode metrics
        episode_rewards.append(episode_reward / steps)
        episode_aois.append(np.mean(episode_aoi))
        episode_losses.append(episode_loss / steps)
        
        # Print progress
        if (episode + 1) % 50 == 0:
            print(f"Episode {episode + 1}/{num_episodes}")
            print(f"  Avg Reward: {episode_rewards[-1]:.4f}")
            print(f"  Avg AoI: {episode_aois[-1]:.4f}")
            print(f"  Epsilon: {agent.epsilon:.4f}")
            print(f"  Loss: {episode_losses[-1]:.4f}")
            print("-" * 50)
    
    return agent, episode_rewards, episode_aois, episode_losses


def plot_results(rewards, aois, losses):
    """Plot training results"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Plot rewards
    axes[0].plot(rewards)
    axes[0].set_title('Average Reward per Episode')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward')
    axes[0].grid(True)
    
    # Plot AoI
    axes[1].plot(aois)
    axes[1].set_title('Average AoI per Episode')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('AoI (seconds)')
    axes[1].grid(True)
    
    # Plot loss
    axes[2].plot(losses)
    axes[2].set_title('Training Loss per Episode')
    axes[2].set_xlabel('Episode')
    axes[2].set_ylabel('Loss')
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig('/home/claude/training_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Training results plot saved to 'training_results.png'")


if __name__ == "__main__":
    # Train the agent
    print("=" * 50)
    print("Dueling DDQN for Vehicular Fog Network AoI Optimization")
    print("=" * 50)
    print()
    
    agent, rewards, aois, losses = train_dueling_ddqn(num_episodes=500, num_vehicles=30)
    
    print()
    print("Training completed!")
    print(f"Final average reward: {np.mean(rewards[-50:]):.4f}")
    print(f"Final average AoI: {np.mean(aois[-50:]):.4f}")
    
    # Plot results
    plot_results(rewards, aois, losses)
    
    # Save the trained model
    torch.save(agent.online_network.state_dict(), '/home/claude/dueling_ddqn_model.pth')
    print("Model saved to 'dueling_ddqn_model.pth'")
