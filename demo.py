"""
Quick Demo Script for Vehicular Fog Network Optimization
This script demonstrates the Dueling DDQN algorithm in action
"""

import numpy as np
import matplotlib.pyplot as plt
from vehicular_fog_dueling_ddqn import (
    VehicularFogEnvironment, 
    DuelingDDQNAgent,
    train_dueling_ddqn
)

def visualize_network(env, episode=0):
    """Visualize the vehicular fog network"""
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Plot RSUs
    rsu_positions = env.rsu_positions
    for idx, pos in enumerate(rsu_positions):
        # Draw RSU coverage area
        circle = plt.Circle(pos, env.max_distance, color='lightblue', alpha=0.3)
        ax.add_patch(circle)
        # Draw RSU
        ax.plot(pos[0], pos[1], 'r^', markersize=20, label='RSU' if idx == 0 else '')
        ax.text(pos[0], pos[1] + 30, f'RSU {idx+1}', ha='center', fontweight='bold')
    
    # Plot vehicles
    vehicle_positions = env.vehicle_positions
    for idx, pos in enumerate(vehicle_positions):
        # Color by AoI
        aoi = env.current_aoi[idx]
        color = 'green' if aoi < env.aoi_threshold else 'red'
        ax.plot(pos[0], pos[1], 'o', color=color, markersize=8)
        
        # Draw velocity vector
        vel = env.vehicle_velocities[idx] * 5  # Scale for visibility
        ax.arrow(pos[0], pos[1], vel[0], vel[1], 
                head_width=10, head_length=10, fc=color, ec=color, alpha=0.5)
    
    ax.set_xlim(-50, env.area_size + 50)
    ax.set_ylim(-50, env.area_size + 50)
    ax.set_aspect('equal')
    ax.set_title(f'Vehicular Fog Network - Episode {episode}', fontsize=14, fontweight='bold')
    ax.set_xlabel('X Position (m)', fontsize=12)
    ax.set_ylabel('Y Position (m)', fontsize=12)
    ax.legend(['RSU', 'Vehicle (Good AoI)', 'Vehicle (High AoI)'], loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def quick_demo(num_episodes=100):
    """Run a quick demonstration"""
    print("=" * 60)
    print("VEHICULAR FOG NETWORK - QUICK DEMO")
    print("=" * 60)
    print()
    print("Scenario:")
    print("- 20 vehicles moving in a city area")
    print("- 3 RSUs providing fog computing services")
    print("- Goal: Minimize Age of Information (AoI)")
    print("- Method: Dueling DDQN reinforcement learning")
    print()
    print("=" * 60)
    
    # Create environment
    env = VehicularFogEnvironment(num_vehicles=20, num_rsus=3)
    
    # Visualize initial state
    print("\nGenerating initial network visualization...")
    fig = visualize_network(env, episode=0)
    plt.savefig('/home/claude/network_visualization.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("✓ Saved to 'network_visualization.png'")
    
    # Train agent
    print(f"\nTraining Dueling DDQN for {num_episodes} episodes...")
    print("-" * 60)
    
    agent, rewards, aois, losses = train_dueling_ddqn(
        num_episodes=num_episodes, 
        num_vehicles=20
    )
    
    # Results
    print("\n" + "=" * 60)
    print("DEMO RESULTS")
    print("=" * 60)
    print(f"Initial Average AoI: {np.mean(aois[:10]):.4f} seconds")
    print(f"Final Average AoI: {np.mean(aois[-10:]):.4f} seconds")
    print(f"Improvement: {(1 - np.mean(aois[-10:])/np.mean(aois[:10]))*100:.2f}%")
    print()
    print(f"Initial Average Reward: {np.mean(rewards[:10]):.4f}")
    print(f"Final Average Reward: {np.mean(rewards[-10:]):.4f}")
    print(f"Improvement: {(np.mean(rewards[-10:])/np.mean(rewards[:10]) - 1)*100:.2f}%")
    print("=" * 60)
    
    # Visualize final state
    print("\nGenerating final network visualization...")
    state = env.reset()
    for _ in range(50):  # Run for a few steps
        action = agent.select_action(state)
        state, _, _, _ = env.step(action)
    
    fig = visualize_network(env, episode=num_episodes)
    plt.savefig('/home/claude/network_final.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("✓ Saved to 'network_final.png'")
    
    # Create performance plots
    print("\nGenerating performance plots...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Smoothed rewards
    window = 10
    smoothed_rewards = np.convolve(rewards, np.ones(window)/window, mode='valid')
    axes[0, 0].plot(smoothed_rewards, color='blue', linewidth=2)
    axes[0, 0].set_title('Training Reward (Smoothed)', fontweight='bold')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Smoothed AoI
    smoothed_aois = np.convolve(aois, np.ones(window)/window, mode='valid')
    axes[0, 1].plot(smoothed_aois, color='red', linewidth=2)
    axes[0, 1].set_title('Average AoI (Smoothed)', fontweight='bold')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('AoI (seconds)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Loss
    smoothed_loss = np.convolve(losses, np.ones(window)/window, mode='valid')
    axes[1, 0].plot(smoothed_loss, color='green', linewidth=2)
    axes[1, 0].set_title('Training Loss (Smoothed)', fontweight='bold')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].grid(True, alpha=0.3)
    
    # AoI distribution
    axes[1, 1].hist(aois[-50:], bins=20, color='purple', alpha=0.7, edgecolor='black')
    axes[1, 1].axvline(env.aoi_threshold, color='red', linestyle='--', linewidth=2, label='Threshold')
    axes[1, 1].set_title('AoI Distribution (Last 50 Episodes)', fontweight='bold')
    axes[1, 1].set_xlabel('AoI (seconds)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/claude/demo_results.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("✓ Saved to 'demo_results.png'")
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETED!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  1. network_visualization.png - Initial network state")
    print("  2. network_final.png - Final network state")
    print("  3. demo_results.png - Training performance metrics")
    print("  4. training_results.png - Detailed training curves")
    print("  5. dueling_ddqn_model.pth - Trained model weights")
    print("=" * 60)

def test_environment():
    """Test the environment setup"""
    print("\n" + "=" * 60)
    print("TESTING ENVIRONMENT")
    print("=" * 60)
    
    env = VehicularFogEnvironment(num_vehicles=10, num_rsus=2)
    
    print(f"\nEnvironment Configuration:")
    print(f"  Number of vehicles: {env.num_vehicles}")
    print(f"  Number of RSUs: {env.num_rsus}")
    print(f"  Maximum RSU coverage: {env.max_distance} meters")
    print(f"  Area size: {env.area_size}x{env.area_size} meters")
    print(f"  AoI threshold: {env.aoi_threshold} seconds")
    
    print(f"\nState space size: {env.get_state_size()}")
    print(f"Action space size: {env.get_action_size()}")
    
    # Test a few steps
    print("\nRunning test episode...")
    state = env.reset()
    total_reward = 0
    
    for step in range(10):
        action = np.random.randint(0, 2, env.num_vehicles)
        next_state, reward, done, info = env.step(action)
        total_reward += reward
        
        if step % 3 == 0:
            print(f"  Step {step}: Reward={reward:.4f}, Avg AoI={info['avg_aoi']:.4f}, Selected={info['num_selected']}")
        
        state = next_state
        if done:
            break
    
    print(f"\nTest completed. Total reward: {total_reward:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    # Test environment first
    test_environment()
    
    # Run quick demo
    quick_demo(num_episodes=100)
