"""
Simple Speed Reduction Test
Focused test for speed reduction from 200 to 50 m/s
"""

import numpy as np
import matplotlib.pyplot as plt

# Import simulation modules
from aircraft_parameters import AircraftParameters
from state_vector import State, Controls
from flight_simulator import FlightSimulator
from control_system import AutopilotController, AutopilotCommands, ControllerGains

def simple_speed_reduction_test():
    """Simple, focused speed reduction test"""
    print("=" * 50)
    print("SIMPLE SPEED REDUCTION TEST")
    print("Target: 200 m/s → 50 m/s while maintaining 3000m altitude")
    print("=" * 50)
    
    # Setup
    params = AircraftParameters()
    simulator = FlightSimulator(params, dt=0.01)  # 20ms timestep for speed
    
    # Initial condition - start at a reasonable flight condition
    initial_state = State()
    initial_state.u = 200.0      # 200 m/s forward velocity
    initial_state.z = -3000.0    # 3000m altitude
    initial_state.theta = 0.0   # Small pitch angle (~1°)
    
    print(f"Initial: {initial_state.get_velocity_magnitude():.1f} m/s at {initial_state.get_altitude():.0f} m")
    
    # Create autopilot with strong gains
    gains = ControllerGains()
    gains.speed_kp = 0.25    # Strong speed response
    gains.speed_ki = 0.03    # Good integral action
    gains.alt_kp = 0.01       # Very strong altitude hold
    gains.alt_ki = 0.001      # Strong altitude integral
    gains.climb_kp = 0.02    # Strong climb rate response
    gains.climb_ki = 0.005    # Good climb integral
    
    autopilot = AutopilotController(gains)
    
    # Simple step-wise speed reduction
    def simple_autopilot_control(time: float, state: State) -> Controls:
        commands = AutopilotCommands()
        
        # Always hold altitude
        commands.altitude_cmd = 3000.0
        commands.altitude_hold = True
        
        # Step-wise speed reduction every 40 seconds
        if time < 40.0:
            commands.airspeed_cmd = 200.0
        elif time < 150.0:
            commands.airspeed_cmd = 200.0
        elif time < 200.0:
            commands.airspeed_cmd = 150.0
        else:
            commands.airspeed_cmd = 150.0
        
        commands.speed_hold = True
        
        # Get autopilot controls
        controls = autopilot.update(state, commands, 0.01)
        
        # Debug output every 10 seconds
        if abs(time % 10.0) < 0.04:  # Every ~10 seconds
            current_speed = state.get_velocity_magnitude()
            current_alt = state.get_altitude()
            print(f"  t={time:5.1f}s: V={current_speed:5.1f} m/s (cmd:{commands.airspeed_cmd:5.1f}), "
                  f"h={current_alt:5.0f} m, δt={controls.delta_t:.3f}, "
                  f"δe={np.degrees(controls.delta_e):4.1f}°")
        
        return controls
    
    # Run simulation
    print("\nRunning 160-second simulation...")
    results = simulator.simulate(300.0, initial_state, simple_autopilot_control)
    
    # Analyze results
    final_speed = results['airspeed'][-1]
    final_altitude = results['altitude'][-1]
    min_altitude = np.min(results['altitude'])
    max_altitude = np.max(results['altitude'])
    alt_range = max_altitude - min_altitude
    
    print(f"\nRESULTS:")
    print(f"  Initial speed: {results['airspeed'][0]:.1f} m/s")
    print(f"  Final speed: {final_speed:.1f} m/s (target: 50.0 m/s)")
    print(f"  Speed error: {abs(final_speed - 50.0):.1f} m/s")
    print(f"  Initial altitude: {results['altitude'][0]:.0f} m")
    print(f"  Final altitude: {final_altitude:.0f} m (target: 3000 m)")
    print(f"  Altitude range: {min_altitude:.0f} to {max_altitude:.0f} m ({alt_range:.0f} m span)")
    
    # Success criteria
    speed_ok = abs(final_speed - 50.0) < 20.0     # Within 20 m/s
    altitude_ok = alt_range < 1000.0               # Less than 1000m altitude variation
    no_crash = min_altitude > -100.0               # Didn't crash
    
    print(f"\nPERFORMANCE:")
    print(f"  Speed control: {'✅' if speed_ok else '❌'} ({'PASS' if speed_ok else 'FAIL'})")
    print(f"  Altitude control: {'✅' if altitude_ok else '❌'} ({'PASS' if altitude_ok else 'FAIL'})")
    print(f"  No crash: {'✅' if no_crash else '❌'} ({'PASS' if no_crash else 'FAIL'})")
    
    overall_success = speed_ok and altitude_ok and no_crash
    print(f"  Overall: {'🎉 SUCCESS' if overall_success else '❌ NEEDS WORK'}")
    
    # Simple plot
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8))
    fig.suptitle('Simple Speed Reduction Test Results')
    
    times = results['time']
    
    # Speed plot
    ax1.plot(times, results['airspeed'], 'b-', linewidth=2, label='Actual')
    ax1.axhline(y=200, color='r', linestyle='--', alpha=0.5)
    ax1.axhline(y=150, color='r', linestyle='--', alpha=0.5)
    ax1.axhline(y=100, color='r', linestyle='--', alpha=0.5)
    ax1.axhline(y=50, color='r', linestyle='--', alpha=0.5, label='Targets')
    ax1.set_ylabel('Airspeed (m/s)')
    ax1.set_title('Airspeed Control')
    ax1.grid(True)
    ax1.legend()
    
    # Altitude plot
    ax2.plot(times, results['altitude'], 'g-', linewidth=2, label='Actual')
    ax2.axhline(y=3000, color='r', linestyle='--', alpha=0.7, label='Target')
    ax2.set_ylabel('Altitude (m)')
    ax2.set_title('Altitude Hold')
    ax2.grid(True)
    ax2.legend()
    
    # Controls plot
    ax3.plot(times, results['controls'][:, 3], 'purple', linewidth=2, label='Throttle')
    ax3.plot(times, np.degrees(results['controls'][:, 0])/10, 'orange', linewidth=2, label='Elevator/10 (deg)')
    ax3.set_ylabel('Control Setting')
    ax3.set_xlabel('Time (s)')
    ax3.set_title('Control Activity')
    ax3.grid(True)
    ax3.legend()
    
    plt.tight_layout()
    plt.show()
    
    return results, overall_success

def minimal_autopilot_test():
    """Minimal test to verify autopilot is working at all"""
    print("\n" + "=" * 50)
    print("MINIMAL AUTOPILOT TEST")
    print("Simple altitude and speed hold test")
    print("=" * 50)
    
    # Very basic setup
    params = AircraftParameters()
    simulator = FlightSimulator(params, dt=0.01)  # Large timestep for speed
    
    # Start with simple condition
    initial_state = State()
    initial_state.u = 150.0
    initial_state.z = -3000.0
    
    autopilot = AutopilotController()
    
    def minimal_control(time: float, state: State) -> Controls:
        commands = AutopilotCommands()
        commands.altitude_cmd = 3000.0
        commands.airspeed_cmd = 120.0  # Slight speed reduction
        commands.altitude_hold = True
        commands.speed_hold = True
        
        return autopilot.update(state, commands, 0.01)
    
    print("Running 30-second minimal test...")
    try:
        results = simulator.simulate(30.0, initial_state, minimal_control)
        
        speed_change = results['airspeed'][-1] - results['airspeed'][0]
        alt_change = results['altitude'][-1] - results['altitude'][0]
        
        print(f"  Speed: {results['airspeed'][0]:.1f} → {results['airspeed'][-1]:.1f} m/s (Δ={speed_change:+.1f})")
        print(f"  Altitude: {results['altitude'][0]:.0f} → {results['altitude'][-1]:.0f} m (Δ={alt_change:+.0f})")
        
        # Very basic success criteria
        working = abs(alt_change) < 500 and not np.any(results['altitude'] < -100)
        print(f"  Basic autopilot: {'✅ WORKING' if working else '❌ NOT WORKING'}")
        
        return working
        
    except Exception as e:
        print(f"  ❌ Minimal test failed: {e}")
        return False

def main():
    """Run the simple speed reduction tests"""
    print("SIMPLE SPEED REDUCTION TEST SUITE")
    print("=" * 50)
    
    # First, verify basic autopilot functionality
    basic_working = minimal_autopilot_test()
    
    if not basic_working:
        print("\n❌ Basic autopilot not working - stopping here")
        return
    
    # Run the main speed reduction test
    print("\n" + "=" * 50)
    try:
        results, success = simple_speed_reduction_test()
        
        if success:
            print(f"\n🎉 SPEED REDUCTION TEST PASSED!")
            print("The autopilot successfully reduced speed from 200 to 50 m/s")
            print("while maintaining reasonable altitude control.")
        else:
            print(f"\n⚠️  SPEED REDUCTION TEST NEEDS IMPROVEMENT")
            print("The autopilot attempted the speed reduction but didn't")
            print("meet all success criteria. Check the plots for details.")
            
    except Exception as e:
        print(f"\n❌ Speed reduction test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
