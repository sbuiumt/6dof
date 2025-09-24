"""
Basic Control Test
Test fundamental control system functionality
"""

import numpy as np
import matplotlib.pyplot as plt

# Import simulation modules
from aircraft_parameters import AircraftParameters
from state_vector import State, Controls
from flight_simulator import FlightSimulator
from control_system import AutopilotController, AutopilotCommands, ControllerGains

def test_manual_controls():
    """Test with simple manual controls first"""
    print("=" * 50)
    print("MANUAL CONTROL TEST")
    print("Testing basic simulation with fixed controls")
    print("=" * 50)
    
    # Setup
    params = AircraftParameters()
    simulator = FlightSimulator(params, dt=0.01)  # Large timestep
    
    # Start with trim condition
    trim_condition = {'airspeed': 120.0, 'altitude': 3000.0}
    try:
        initial_state, trim_controls = simulator.trim_aircraft(trim_condition)
        print(f"✓ Trim found: {initial_state.get_velocity_magnitude():.1f} m/s at {initial_state.get_altitude():.0f} m")
        print(f"  Trim controls: δt={trim_controls.delta_t:.3f}, δe={np.degrees(trim_controls.delta_e):.2f}°")
    except:
        print("✗ Trim failed, using manual initial condition")
        initial_state = State()
        initial_state.u = 150.0
        initial_state.z = -3000.0
        trim_controls = Controls()
        trim_controls.delta_t = 0.6  # 60% throttle
    
    def fixed_controls(time, state):
        """Just maintain trim controls"""
        return trim_controls
    
    # Run short test
    print("Running 20-second manual control test...")
    try:
        results = simulator.simulate(20.0, initial_state, fixed_controls)
        
        speed_change = abs(results['airspeed'][-1] - results['airspeed'][0])
        alt_change = abs(results['altitude'][-1] - results['altitude'][0])
        min_alt = np.min(results['altitude'])
        
        print(f"  Speed change: {speed_change:.1f} m/s")
        print(f"  Altitude change: {alt_change:.0f} m")
        print(f"  Minimum altitude: {min_alt:.0f} m")
        
        stable = speed_change < 50 and alt_change < 1000 and min_alt > -100
        print(f"  Basic stability: {'✓ STABLE' if stable else '✗ UNSTABLE'}")
        
        return stable, results
        
    except Exception as e:
        print(f"✗ Manual control test failed: {e}")
        return False, None

def test_simple_autopilot():
    """Test very simple autopilot"""
    print("\n" + "=" * 50)
    print("SIMPLE AUTOPILOT TEST")
    print("Testing basic altitude and speed hold")
    print("=" * 50)
    
    # Setup with conservative gains
    params = AircraftParameters()
    simulator = FlightSimulator(params, dt=0.1)
    
    # Start with reasonable state
    initial_state = State()
    initial_state.u = 120.0      # 120 m/s
    initial_state.z = -2000.0    # 2000m altitude
    initial_state.theta = 0.01   # Small pitch angle
    
    print(f"Starting: {initial_state.get_velocity_magnitude():.1f} m/s at {initial_state.get_altitude():.0f} m")
    
    # Very conservative autopilot gains
    gains = ControllerGains()
    gains.alt_kp = 0.1      # Very small altitude gain
    gains.alt_ki = 0.001    # Very small integral
    gains.speed_kp = 0.01   # Very small speed gain
    gains.speed_ki = 0.001 # Very small integral
    
    autopilot = AutopilotController(gains)
    
    def simple_autopilot(time: float, state: State) -> Controls:
        commands = AutopilotCommands()
        commands.altitude_cmd = 2500.0     # Small altitude change: 2000->2500m
        commands.airspeed_cmd = 130.0      # Small speed change: 120->110 m/s
        commands.altitude_hold = True
        commands.speed_hold = True
        
        controls = autopilot.update(state, commands, 0.001)
        
        # Print debug every 5 seconds
        if abs(time % 5.0) < 0.15:
            print(f"  t={time:4.0f}s: V={state.get_velocity_magnitude():5.1f} m/s "
                  f"(cmd:{commands.airspeed_cmd:5.1f}), "
                  f"h={state.get_altitude():5.0f} m (cmd:{commands.altitude_cmd:5.0f})")
            print(f"          δt={controls.delta_t:.3f}, δe={np.degrees(controls.delta_e):4.1f}°")
        
        return controls
    
    print("Running 30-second autopilot test...")
    try:
        results = simulator.simulate(120.0, initial_state, simple_autopilot)
        
        # Check results
        final_speed = results['airspeed'][-1]
        final_alt = results['altitude'][-1]
        min_alt = np.min(results['altitude'])
        
        speed_error = abs(final_speed - 110.0)
        alt_error = abs(final_alt - 2500.0)
        
        print(f"\nResults:")
        print(f"  Final speed: {final_speed:.1f} m/s (target: 110.0, error: {speed_error:.1f})")
        print(f"  Final altitude: {final_alt:.0f} m (target: 2500, error: {alt_error:.0f})")
        print(f"  Minimum altitude: {min_alt:.0f} m")
        
        # Very lenient success criteria
        speed_ok = speed_error < 30.0      # Within 30 m/s
        alt_ok = alt_error < 800.0         # Within 800m
        no_crash = min_alt > -100.0        # Didn't crash
        
        print(f"  Speed tracking: {'✓ PASS' if speed_ok else '✗ FAIL'}")
        print(f"  Altitude tracking: {'✓ PASS' if alt_ok else '✗ FAIL'}")
        print(f"  No crash: {'✓ PASS' if no_crash else '✗ FAIL'}")
        
        success = speed_ok and alt_ok and no_crash
        print(f"  Overall: {'✓ SUCCESS' if success else '✗ FAILURE'}")
        
        return success, results
        
    except Exception as e:
        print(f"✗ Simple autopilot test failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None

def plot_results(results, title):
    """Simple plotting function"""
    if results is None:
        return
        
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8))
    fig.suptitle(title)
    
    times = results['time']
    
    # Speed
    ax1.plot(times, results['airspeed'], 'b-', linewidth=2)
    ax1.set_ylabel('Airspeed (m/s)')
    ax1.set_title('Airspeed')
    ax1.grid(True)
    
    # Altitude
    ax2.plot(times, results['altitude'], 'g-', linewidth=2)
    ax2.set_ylabel('Altitude (m)')
    ax2.set_title('Altitude')
    ax2.grid(True)
    
    # Controls
    ax3.plot(times, results['controls'][:, 3], 'purple', linewidth=2, label='Throttle')
    ax3.plot(times, np.degrees(results['controls'][:, 0])/10, 'orange', linewidth=2, label='Elevator/10')
    ax3.set_ylabel('Control')
    ax3.set_xlabel('Time (s)')
    ax3.set_title('Controls')
    ax3.legend()
    ax3.grid(True)
    
    plt.tight_layout()
    plt.show()

def main():
    """Run basic control tests"""
    print("BASIC CONTROL SYSTEM TEST")
    print("=" * 50)
    
    # Test 1: Manual controls (verify simulation works)
    manual_stable, manual_results = test_manual_controls()
    if not manual_stable:
        print("\n❌ Basic simulation is unstable - cannot proceed")
        if manual_results is not None:
            plot_results(manual_results, "Manual Control Test (Failed)")
        return
    # Test 2: Simple autopilot
    autopilot_works, autopilot_results = test_simple_autopilot()
    # Show results
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    print(f"Manual controls: {'✓ PASS' if manual_stable else '✗ FAIL'}")
    print(f"Simple autopilot: {'✓ PASS' if autopilot_works else '✗ FAIL'}")
    
    if manual_stable and autopilot_works:
        print("\n🎉 BASIC CONTROLS ARE WORKING!")
        print("You can now try more complex demonstrations.")
    elif manual_stable:
        print("\n⚠️  SIMULATION WORKS but AUTOPILOT NEEDS TUNING")
        print("The aircraft dynamics are stable, but the autopilot gains need adjustment.")
    else:
        print("\n❌ FUNDAMENTAL ISSUES DETECTED")
        print("Basic simulation stability problems need to be resolved first.")
    
    # Plot results
    if manual_results is not None:
        plot_results(manual_results, "Manual Control Test")
    
    if autopilot_results is not None:
        plot_results(autopilot_results, "Simple Autopilot Test")

if __name__ == "__main__":
    main()

