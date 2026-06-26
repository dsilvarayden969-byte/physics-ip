"""
Projectile Motion with Air Resistance
======================================
Compares ideal (vacuum) trajectory with realistic trajectory including
quadratic air drag: F_drag = -½ρCdA|v|v

Author: [Your Name]
Physics IP Project
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

# =============================================================================
# PHYSICAL CONSTANTS AND PARAMETERS
# =============================================================================

@dataclass
class Projectile:
    """Properties of the projectile."""
    mass: float = 0.145        # kg (baseball)
    diameter: float = 0.074    # m
    drag_coeff: float = 0.47   # Cd for a sphere
    
    @property
    def cross_section_area(self) -> float:
        return np.pi * (self.diameter / 2) ** 2

@dataclass
class Environment:
    """Environmental conditions."""
    g: float = 9.81            # m/s² (gravitational acceleration)
    air_density: float = 1.225 # kg/m³ (at sea level, 15°C)

@dataclass
class LaunchConditions:
    """Initial launch parameters."""
    velocity: float = 40.0     # m/s
    angle_deg: float = 45.0    # degrees
    height: float = 0.0        # m (initial height)
    
    @property
    def angle_rad(self) -> float:
        return np.radians(self.angle_deg)
    
    @property
    def vx0(self) -> float:
        return self.velocity * np.cos(self.angle_rad)
    
    @property
    def vy0(self) -> float:
        return self.velocity * np.sin(self.angle_rad)

# =============================================================================
# SIMULATION ENGINE
# =============================================================================

def simulate_with_drag(projectile: Projectile, 
                       env: Environment, 
                       launch: LaunchConditions,
                       dt: float = 0.001) -> dict:
    """
    Simulate projectile motion WITH air resistance using Euler's method.
    
    Drag force: F_drag = ½ρCdA|v|²  (opposite to velocity direction)
    
    Returns dictionary with time, x, y, vx, vy arrays.
    """
    # Drag coefficient factor: k = ½ρCdA/m
    k = (0.5 * env.air_density * projectile.drag_coeff * 
         projectile.cross_section_area / projectile.mass)
    
    # Initialize arrays
    t_list, x_list, y_list = [0.0], [0.0], [launch.height]
    vx_list, vy_list = [launch.vx0], [launch.vy0]
    
    # Current state
    x, y = 0.0, launch.height
    vx, vy = launch.vx0, launch.vy0
    t = 0.0
    
    # Integrate until projectile hits ground
    while y >= 0:
        # Speed and drag acceleration magnitude
        v = np.sqrt(vx**2 + vy**2)
        a_drag = k * v**2
        
        # Acceleration components (drag opposes velocity)
        if v > 0:
            ax = -a_drag * (vx / v)
            ay = -env.g - a_drag * (vy / v)
        else:
            ax = 0
            ay = -env.g
        
        # Euler step
        vx += ax * dt
        vy += ay * dt
        x += vx * dt
        y += vy * dt
        t += dt
        
        # Store values
        t_list.append(t)
        x_list.append(x)
        y_list.append(y)
        vx_list.append(vx)
        vy_list.append(vy)
    
    return {
        't': np.array(t_list),
        'x': np.array(x_list),
        'y': np.array(y_list),
        'vx': np.array(vx_list),
        'vy': np.array(vy_list)
    }

def simulate_ideal(env: Environment, 
                   launch: LaunchConditions,
                   dt: float = 0.001) -> dict:
    """
    Simulate projectile motion WITHOUT air resistance (analytical solution).
    
    x(t) = v₀cos(θ)t
    y(t) = v₀sin(θ)t - ½gt²
    """
    # Time of flight (analytical)
    t_flight = (launch.vy0 + np.sqrt(launch.vy0**2 + 2*env.g*launch.height)) / env.g
    
    t = np.arange(0, t_flight, dt)
    x = launch.vx0 * t
    y = launch.height + launch.vy0 * t - 0.5 * env.g * t**2
    vx = np.full_like(t, launch.vx0)
    vy = launch.vy0 - env.g * t
    
    return {'t': t, 'x': x, 'y': y, 'vx': vx, 'vy': vy}

# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def calculate_metrics(data: dict, label: str) -> dict:
    """Calculate key metrics from trajectory data."""
    max_height_idx = np.argmax(data['y'])
    
    return {
        'label': label,
        'range': data['x'][np.where(data['y'] >= 0)[0][-1]],
        'max_height': data['y'][max_height_idx],
        'time_of_flight': data['t'][np.where(data['y'] >= 0)[0][-1]],
        'time_to_apex': data['t'][max_height_idx],
        'impact_speed': np.sqrt(data['vx'][-1]**2 + data['vy'][-1]**2)
    }

def print_comparison(ideal_metrics: dict, drag_metrics: dict):
    """Print formatted comparison table."""
    print("\n" + "="*65)
    print("              PROJECTILE MOTION: RESULTS COMPARISON")
    print("="*65)
    print(f"{'Metric':<25} {'Ideal (No Drag)':<18} {'With Air Drag':<18}")
    print("-"*65)
    print(f"{'Range (m)':<25} {ideal_metrics['range']:<18.2f} {drag_metrics['range']:<18.2f}")
    print(f"{'Maximum Height (m)':<25} {ideal_metrics['max_height']:<18.2f} {drag_metrics['max_height']:<18.2f}")
    print(f"{'Time of Flight (s)':<25} {ideal_metrics['time_of_flight']:<18.2f} {drag_metrics['time_of_flight']:<18.2f}")
    print(f"{'Time to Apex (s)':<25} {ideal_metrics['time_to_apex']:<18.2f} {drag_metrics['time_to_apex']:<18.2f}")
    print(f"{'Impact Speed (m/s)':<25} {ideal_metrics['impact_speed']:<18.2f} {drag_metrics['impact_speed']:<18.2f}")
    print("-"*65)
    
    range_reduction = (1 - drag_metrics['range']/ideal_metrics['range']) * 100
    print(f"\n→ Air resistance reduces range by {range_reduction:.1f}%")
    print("="*65)

# =============================================================================
# VISUALIZATION
# =============================================================================

def create_visualization(ideal: dict, drag: dict, launch: LaunchConditions):
    """Generate comprehensive visualization of the simulation."""
    
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle('Projectile Motion: Effect of Air Resistance', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # Subtitle with launch parameters
    fig.text(0.5, 0.94, 
             f'Launch: v₀ = {launch.velocity} m/s, θ = {launch.angle_deg}°',
             ha='center', fontsize=11, style='italic')
    
    # --- Plot 1: Trajectory Comparison ---
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(ideal['x'], ideal['y'], 'b-', linewidth=2, label='Ideal (no drag)')
    ax1.plot(drag['x'], drag['y'], 'r--', linewidth=2, label='With air resistance')
    ax1.fill_between(ideal['x'], 0, ideal['y'], alpha=0.1, color='blue')
    ax1.fill_between(drag['x'], 0, drag['y'], alpha=0.1, color='red')
    ax1.set_xlabel('Horizontal Distance (m)', fontsize=11)
    ax1.set_ylabel('Height (m)', fontsize=11)
    ax1.set_title('Trajectory Comparison', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)
    ax1.set_xlim(left=0)
    
    # --- Plot 2: Speed vs Time ---
    ax2 = fig.add_subplot(2, 2, 2)
    speed_ideal = np.sqrt(ideal['vx']**2 + ideal['vy']**2)
    speed_drag = np.sqrt(drag['vx']**2 + drag['vy']**2)
    ax2.plot(ideal['t'], speed_ideal, 'b-', linewidth=2, label='Ideal')
    ax2.plot(drag['t'], speed_drag, 'r--', linewidth=2, label='With drag')
    ax2.axhline(y=launch.velocity, color='gray', linestyle=':', alpha=0.7, label='Initial speed')
    ax2.set_xlabel('Time (s)', fontsize=11)
    ax2.set_ylabel('Speed (m/s)', fontsize=11)
    ax2.set_title('Speed vs Time', fontsize=12, fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # --- Plot 3: Velocity Components ---
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(ideal['t'], ideal['vx'], 'b-', linewidth=2, label='vₓ (ideal)')
    ax3.plot(ideal['t'], ideal['vy'], 'b--', linewidth=2, label='vᵧ (ideal)')
    ax3.plot(drag['t'], drag['vx'], 'r-', linewidth=2, label='vₓ (drag)')
    ax3.plot(drag['t'], drag['vy'], 'r--', linewidth=2, label='vᵧ (drag)')
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax3.set_xlabel('Time (s)', fontsize=11)
    ax3.set_ylabel('Velocity (m/s)', fontsize=11)
    ax3.set_title('Velocity Components', fontsize=12, fontweight='bold')
    ax3.legend(loc='upper right', ncol=2)
    ax3.grid(True, alpha=0.3)
    
    # --- Plot 4: Height vs Time ---
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(ideal['t'], ideal['y'], 'b-', linewidth=2, label='Ideal')
    ax4.plot(drag['t'], drag['y'], 'r--', linewidth=2, label='With drag')
    ax4.set_xlabel('Time (s)', fontsize=11)
    ax4.set_ylabel('Height (m)', fontsize=11)
    ax4.set_title('Height vs Time', fontsize=12, fontweight='bold')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(bottom=0)
    
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig('projectile_simulation.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n✓ Figure saved as 'projectile_simulation.png'")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Run the complete simulation."""
    
    print("\n" + "="*65)
    print("     PROJECTILE MOTION WITH AIR RESISTANCE — SIMULATION")
    print("="*65)
    
    # Initialize parameters
    projectile = Projectile(mass=0.145, diameter=0.074, drag_coeff=0.47)
    environment = Environment(g=9.81, air_density=1.225)
    launch = LaunchConditions(velocity=40.0, angle_deg=45.0, height=0.0)
    
    print(f"\nProjectile: m = {projectile.mass} kg, d = {projectile.diameter} m, Cd = {projectile.drag_coeff}")
    print(f"Environment: g = {environment.g} m/s², ρ = {environment.air_density} kg/m³")
    print(f"Launch: v₀ = {launch.velocity} m/s, θ = {launch.angle_deg}°")
    
    # Run simulations
    print("\nRunning simulations...")
    ideal_data = simulate_ideal(environment, launch)
    drag_data = simulate_with_drag(projectile, environment, launch)
    
    # Calculate and display metrics
    ideal_metrics = calculate_metrics(ideal_data, "Ideal")
    drag_metrics = calculate_metrics(drag_data, "With Drag")
    print_comparison(ideal_metrics, drag_metrics)
    
    # Generate visualization
    print("\nGenerating visualization...")
    create_visualization(ideal_data, drag_data, launch)
    
    print("\nSimulation complete!")

if __name__ == "__main__":
    main()
