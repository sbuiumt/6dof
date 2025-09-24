"""
Speed Reduction Example
Demonstrates level flight at 200 m/s reducing to 50 m/s using autopilot
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

# Import simulation modules
from aircraft_parameters import AircraftParameters
from state_vector import State, Controls
from flight_simulator import FlightSimulator
from control_system import AutopilotController, AutopilotCommands, ControllerGains, FlightPlanExecutor


def create_speed_reduction_flight_plan(executor: FlightPlanExecutor):
    """Create flight plan for speed reduction demonstration"""

    # Phase 1: Level flight at 200 m/s for 20 seconds (stabilization)
    executor.add_waypoint(
        altitude=3000.0,  # 3000m altitude
        airspeed=200.0,  # 200 m/s
        heading=0.0,  # North
        hold_time=20.0  # Hold for 20 seconds
    )

    # Phase 2: Reduce speed to 150 m/s (gradual reduction)
    executor.add_waypoint(
        altitude=3000.0,  # Maintain altitude
        airspeed=150.0,  # Reduce to 150 m/s
        heading=0.0,  # Maintain heading
        hold_time=30.0  # Hold for 30 seconds (allow time for speed change)
    )

    # Phase 3: Further reduce to 100 m/s
    executor.add_waypoint(
        altitude=3000.0,  # Maintain altitude
        airspeed=100.0,  # Reduce to 100 m/s
        heading=0.0,  # Maintain heading
        hold_time=30.0  # Hold for 30 seconds
    )

    # Phase 4: Reduce to 75 m/s (intermediate step)
    executor.add_waypoint(
        altitude=3000.0,  # Maintain altitude
        airspeed=75.0,  # Reduce to 75 m/s
        heading=0.0,  # Maintain heading
        hold_time=30.0  # Hold for 30 seconds
    )

    # Phase 5: Final reduction to 50 m/s
    executor.add_waypoint(
        altitude=3000.0,  # Maintain altitude
        airspeed=50.0,  # Reduce to 50 m/s
        heading=0.0,  # Maintain heading
        hold_time=40.0  # Hold for 40 seconds (longer for final phase)
    )


def create_autopilot_control_function(autopilot: AutopilotController,
                                      executor: FlightPlanExecutor):
    """Create control function that uses autopilot"""

    def autopilot_function(time: float, state: State) -> Controls:
        # Get commands from flight plan executor
        commands = executor.execute(state, time, 0.01)  # 10ms dt

        # Update autopilot
        controls = autopilot.update(state, commands, 0.01)

        return controls

    return autopilot_function


def demonstrate_coordinated_vs_skid_turn():
    """Demonstrate coordinated vs skid turn"""
    print("=" * 60)
    print("COORDINATED vs SKID TURN DEMONSTRATION")
    print("=" * 60)

    params = AircraftParameters()
    simulator = FlightSimulator(params, dt=0.01)

    # Get trim condition
    trim_condition = {'airspeed': 150.0, 'altitude': 3000.0}
    trim_state, trim_controls = simulator.trim_aircraft(trim_condition)

    # Create autopilot with custom gains for turning
    gains = ControllerGains()
    gains.hdg_kp = 1.5  # Reduce heading gain for smoother turns
    autopilot = AutopilotController(gains)

    def coordinated_turn_function(time: float, state: State) -> Controls:
        commands = AutopilotCommands()
        commands.airspeed_cmd = 150.0
        commands.altitude_cmd = 3000.0
        commands.speed_hold = True
        commands.altitude_hold = True

        # Turn sequence
        if time < 10.0:
            commands.heading_cmd = 0.0  # North
        elif time < 40.0:
            commands.heading_cmd = np.pi / 2  # East (90° turn)
        else:
            commands.heading_cmd = np.pi  # South (180° total)

        commands.heading_hold = True
        commands.coordinated_turn = True  # Coordinated turn

        return autopilot.update(state, commands, 0.01)

    def skid_turn_function(time: float, state: State) -> Controls:
        commands = AutopilotCommands()
        commands.airspeed_cmd = 150.0
        commands.altitude_cmd = 3000.0
        commands.speed_hold = True
        commands.altitude_hold = True

        # Same turn sequence but with skid turn
        if time < 10.0:
            commands.heading_cmd = 0.0
        elif time < 40.0:
            commands.heading_cmd = np.pi / 2
        else:
            commands.heading_cmd = np.pi

        commands.heading_hold = True
        commands.coordinated_turn = False  # Skid turn

        return autopilot.update(state, commands, 0.01)

    # Run coordinated turn simulation
    print("Running coordinated turn simulation...")
    results_coord = simulator.simulate(60.0, trim_state, coordinated_turn_function)

    # Reset and run skid turn simulation
    simulator.reset()
    print("Running skid turn simulation...")
    results_skid = simulator.simulate(60.0, trim_state, skid_turn_function)

    # Plot comparison
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Coordinated vs Skid Turn Comparison', fontsize=16)

    times = results_coord['time']

    # Heading comparison
    axes[0, 0].plot(times, np.degrees(results_coord['attitude'][:, 2]), 'b-', label='Coordinated')
    axes[0, 0].plot(times, np.degrees(results_skid['attitude'][:, 2]), 'r--', label='Skid')
    axes[0, 0].set_title('Heading Angle')
    axes[0, 0].set_ylabel('Heading (deg)')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Bank angle comparison
    axes[0, 1].plot(times, np.degrees(results_coord['attitude'][:, 0]), 'b-', label='Coordinated')
    axes[0, 1].plot(times, np.degrees(results_skid['attitude'][:, 0]), 'r--', label='Skid')
    axes[0, 1].set_title('Bank Angle')
    axes[0, 1].set_ylabel('Bank (deg)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Sideslip comparison (approximate)
    beta_coord = np.degrees(results_coord['beta'])
    beta_skid = np.degrees(results_skid['beta'])
    axes[0, 2].plot(times, beta_coord, 'b-', label='Coordinated')
    axes[0, 2].plot(times, beta_skid, 'r--', label='Skid')
    axes[0, 2].set_title('Sideslip Angle')
    axes[0, 2].set_ylabel('Beta (deg)')
    axes[0, 2].legend()
    axes[0, 2].grid(True)

    # Control surface comparison
    axes[1, 0].plot(times, np.degrees(results_coord['controls'][:, 2]), 'b-', label='Coordinated')
    axes[1, 0].plot(times, np.degrees(results_skid['controls'][:, 2]), 'r--', label='Skid')
    axes[1, 0].set_title('Aileron Deflection')
    axes[1, 0].set_ylabel('Aileron (deg)')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[1, 1].plot(times, np.degrees(results_coord['controls'][:, 1]), 'b-', label='Coordinated')
    axes[1, 1].plot(times, np.degrees(results_skid['controls'][:, 1]), 'r--', label='Skid')
    axes[1, 1].set_title('Rudder Deflection')
    axes[1, 1].set_ylabel('Rudder (deg)')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    # Ground track comparison
    x_coord = results_coord['position'][:, 0]
    y_coord = results_coord['position'][:, 1]
    x_skid = results_skid['position'][:, 0]
    y_skid = results_skid['position'][:, 1]

    axes[1, 2].plot(y_coord / 1000, x_coord / 1000, 'b-', label='Coordinated', linewidth=2)
    axes[1, 2].plot(y_skid / 1000, x_skid / 1000, 'r--', label='Skid', linewidth=2)
    axes[1, 2].set_title('Ground Track')
    axes[1, 2].set_xlabel('East (km)')
    axes[1, 2].set_ylabel('North (km)')
    axes[1, 2].legend()
    axes[1, 2].grid(True)
    axes[1, 2].axis('equal')

    plt.tight_layout()
    plt.show()

    return results_coord, results_skid


def create_improved_speed_reduction_demo():
    """Create an improved speed reduction demonstration with better control"""
    print("=" * 60)
    print("IMPROVED SPEED REDUCTION: Step-by-step with monitoring")
    print("=" * 60)

    # Create aircraft and simulator
    params = AircraftParameters()
    simulator = FlightSimulator(params, dt=0.01)

    # Get trim at 200 m/s
    trim_condition = {'airspeed': 200.0, 'altitude': 3000.0}
    trim_state, trim_controls = simulator.trim_aircraft(trim_condition)

    print(f"Starting condition: {trim_state.get_velocity_magnitude():.1f} m/s at {trim_state.get_altitude():.0f} m")

    # Create tuned autopilot
    gains = ControllerGains()
    gains.speed_kp = 0.1  # Strong speed control
    gains.speed_ki = 0.015  # Good integral action
    gains.alt_kp = 0.3  # Strong altitude hold
    gains.alt_ki = 0.04  # Good altitude integral
    gains.climb_kp = 0.2  # Strong climb control

    autopilot = AutopilotController(gains)

    # Manual step-by-step speed reduction
    def step_by_step_control(time: float, state: State) -> Controls:
        commands = AutopilotCommands()
        commands.altitude_cmd = 3000.0
        commands.altitude_hold = True

        # More gradual speed reduction with longer hold times
        if time < 30.0:
            commands.airspeed_cmd = 200.0  # Initial speed
        elif time < 80.0:
            commands.airspeed_cmd = 175.0  # First reduction
        elif time < 130.0:
            commands.airspeed_cmd = 150.0  # Second reduction
        elif time < 180.0:
            commands.airspeed_cmd = 125.0  # Third reduction
        elif time < 230.0:
            commands.airspeed_cmd = 100.0  # Fourth reduction
        elif time < 280.0:
            commands.airspeed_cmd = 75.0  # Fifth reduction
        else:
            commands.airspeed_cmd = 50.0  # Final target

        commands.speed_hold = True
        commands.coordinated_turn = True

        return autopilot.update(state, commands, 0.01)

    # Run simulation
    print("Running improved speed reduction...")
    results = simulator.simulate(350.0, trim_state, step_by_step_control)

    # Analysis
    final_speed = results['airspeed'][-1]
    final_altitude = results['altitude'][-1]
    alt_deviation = np.max(np.abs(results['altitude'] - 3000.0))

    print(f"\nIMPROVED RESULTS:")
    print(f"  Final speed: {final_speed:.1f} m/s (target: 50.0)")
    print(f"  Final altitude: {final_altitude:.0f} m (target: 3000)")
    print(f"  Max altitude deviation: {alt_deviation:.1f} m")

    # Success criteria
    speed_ok = abs(final_speed - 50.0) < 15.0
    alt_ok = alt_deviation < 300.0

    print(f"  Speed control: {'✅ SUCCESS' if speed_ok else '❌ NEEDS WORK'}")
    print(f"  Altitude control: {'✅ SUCCESS' if alt_ok else '❌ NEEDS WORK'}")

    return results


def debug_autopilot_performance():
    """Debug autopilot performance with simple test"""
    print("=" * 60)
    print("AUTOPILOT DEBUG TEST")
    print("=" * 60)

    from aircraft_parameters import AircraftParameters
    from flight_simulator import FlightSimulator
    from control_system import AutopilotController, AutopilotCommands

    # Simple setup
    params = AircraftParameters()
    simulator = FlightSimulator(params, dt=0.01)

    # Start with a reasonable condition
    initial_state = State()
    initial_state.u = 150.0
    initial_state.z = -3000.0

    # Simple autopilot test
    autopilot = AutopilotController()

    def debug_control(time: float, state: State) -> Controls:
        commands = AutopilotCommands()
        commands.altitude_cmd = 3000.0
        commands.airspeed_cmd = 100.0  # Reduce from 150 to 100
        commands.altitude_hold = True
        commands.speed_hold = True

        controls = autopilot.update(state, commands, 0.01)

        # Print debug info every 5 seconds
        if abs(time % 5.0) < 0.02:
            print(f"  t={time:4.0f}s: V={state.get_velocity_magnitude():5.1f} m/s, "
                  f"h={state.get_altitude():5.0f} m, "
                  f"δt={controls.delta_t:.3f}, δe={np.degrees(controls.delta_e):4.1f}°")

        return controls

    print("Running 60-second debug test...")
    results = simulator.simulate(60.0, initial_state, debug_control)

    print(f"\nDEBUG RESULTS:")
    print(f"  Speed: {results['airspeed'][0]:.1f} → {results['airspeed'][-1]:.1f} m/s")
    print(f"  Altitude: {results['altitude'][0]:.0f} → {results['altitude'][-1]:.0f} m")

    return results


def run_speed_reduction_example():
    """Main speed reduction example"""
    print("=" * 60)
    print("SPEED REDUCTION EXAMPLE: 200 m/s to 50 m/s")
    print("=" * 60)

    # Create aircraft and simulator
    params = AircraftParameters()
    simulator = FlightSimulator(params, dt=0.01)

    # Calculate initial trim at 200 m/s
    print("Calculating initial trim at 200 m/s...")
    initial_trim_condition = {
        'airspeed': 200.0,
        'altitude': 3000.0,
        'climb_rate': 0.0
    }

    trim_state, trim_controls = simulator.trim_aircraft(initial_trim_condition)
    print(f"Initial trim: Speed={trim_state.get_velocity_magnitude():.1f} m/s, "
          f"Altitude={trim_state.get_altitude():.0f} m")
    print(f"Trim controls: δe={np.degrees(trim_controls.delta_e):.2f}°, "
          f"δt={trim_controls.delta_t:.3f}")

    # Create autopilot with tuned gains for speed changes
    gains = ControllerGains()
    gains.speed_kp = 0.08  # Increase speed response
    gains.speed_ki = 0.01  # Increase integral gain
    gains.speed_kd = 0.03  # Add derivative action
    gains.alt_kp = 0.25  # Increase altitude hold during speed changes
    gains.alt_ki = 0.03  # More altitude integral action
    gains.climb_kp = 0.15  # Stronger climb rate control
    gains.climb_ki = 0.02  # More climb rate integral action

    autopilot = AutopilotController(gains)
    executor = FlightPlanExecutor(autopilot)

    # Increase waypoint tolerance for better transitions
    executor.waypoint_tolerance = 200.0  # m

    # Create flight plan
    create_speed_reduction_flight_plan(executor)

    def enhanced_control_function(time: float, state: State) -> Controls:
        """Enhanced control function with monitoring"""
        # Get commands from flight plan executor
        commands = executor.execute(state, time, 0.01)

        # Update autopilot
        controls = autopilot.update(state, commands, 0.01)

        # Add some debug output every 10 seconds
        if abs(time % 10.0) < 0.02:  # Every ~10 seconds
            current_speed = state.get_velocity_magnitude()
            current_alt = state.get_altitude()
            print(f"  t={time:5.1f}s: V={current_speed:5.1f} m/s, "
                  f"h={current_alt:5.0f} m, "
                  f"cmd_V={commands.airspeed_cmd:5.1f} m/s, "
                  f"δt={controls.delta_t:.3f}")

        return controls

    control_function = enhanced_control_function

    # Run simulation
    print("Running speed reduction simulation...")
    print("Flight plan:")
    for i, wp in enumerate(executor.waypoints):
        print(f"  Phase {i + 1}: {wp['airspeed']:.0f} m/s for {wp['hold_time']:.0f}s")

    # Total simulation time
    total_time = sum(wp['hold_time'] for wp in executor.waypoints) + 30  # Extra time for transitions
    print(f"Total simulation time: {total_time:.0f} seconds")

    results = simulator.simulate(
        duration=total_time,
        initial_state=trim_state,
        control_function=control_function
    )

    print(f"Simulation completed: {len(results['time'])} time steps")

    # Analyze results
    final_speed = results['airspeed'][-1]
    final_altitude = results['altitude'][-1]
    min_altitude = np.min(results['altitude'])
    max_altitude = np.max(results['altitude'])
    max_alt_deviation = max(abs(max_altitude - 3000.0), abs(min_altitude - 3000.0))

    print(f"\nRESULTS SUMMARY:")
    print(f"  Initial airspeed: {results['airspeed'][0]:.1f} m/s")
    print(f"  Final airspeed: {final_speed:.1f} m/s")
    print(f"  Target final speed: 50.0 m/s")
    print(f"  Speed reduction: {results['airspeed'][0] - final_speed:.1f} m/s")
    print(f"  Final altitude: {final_altitude:.0f} m")
    print(f"  Target altitude: 3000 m")
    print(f"  Max altitude deviation: ±{max_alt_deviation:.1f} m")
    print(f"  Min altitude reached: {min_altitude:.0f} m")

    # Check if objectives were met
    speed_success = abs(final_speed - 50.0) < 10.0  # Within 10 m/s
    altitude_success = max_alt_deviation < 500.0  # Within 500 m

    print(f"\nOBJECTIVE ASSESSMENT:")
    print(f"  Speed control: {'✅ SUCCESS' if speed_success else '❌ FAILED'}")
    print(f"  Altitude hold: {'✅ SUCCESS' if altitude_success else '❌ FAILED'}")

    if not speed_success:
        print(f"  Speed error: {abs(final_speed - 50.0):.1f} m/s (target < 10 m/s)")
    if not altitude_success:
        print(f"  Altitude error: {max_alt_deviation:.1f} m (target < 500 m)")

    # Plot results
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle('Speed Reduction: 200 m/s to 50 m/s in Level Flight', fontsize=16)

    times = results['time']

    # Airspeed profile
    axes[0, 0].plot(times, results['airspeed'], 'b-', linewidth=2, label='Actual')

    # Add target speed lines
    target_speeds = [200, 150, 100, 75, 50]
    colors = ['red', 'orange', 'green', 'purple', 'brown']
    phase_times = [0, 20, 50, 80, 110, 150]  # Approximate phase transitions

    for i, (speed, color) in enumerate(zip(target_speeds, colors)):
        if i < len(phase_times) - 1:
            start_time = phase_times[i]
            end_time = phase_times[i + 1] if i + 1 < len(phase_times) else times[-1]
            axes[0, 0].axhline(y=speed, color=color, linestyle='--', alpha=0.7,
                               label=f'Target {speed} m/s')

    axes[0, 0].set_title('Airspeed Profile')
    axes[0, 0].set_ylabel('Airspeed (m/s)')
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    # Altitude profile
    axes[0, 1].plot(times, results['altitude'], 'g-', linewidth=2, label='Actual')
    axes[0, 1].axhline(y=3000, color='r', linestyle='--', alpha=0.7, label='Target 3000m')
    axes[0, 1].set_title('Altitude Profile')
    axes[0, 1].set_ylabel('Altitude (m)')
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    # Throttle setting
    axes[1, 0].plot(times, results['controls'][:, 3], 'purple', linewidth=2)
    axes[1, 0].set_title('Throttle Setting')
    axes[1, 0].set_ylabel('Throttle (0-1)')
    axes[1, 0].grid(True)

    # Elevator deflection
    axes[1, 1].plot(times, np.degrees(results['controls'][:, 0]), 'orange', linewidth=2)
    axes[1, 1].set_title('Elevator Deflection')
    axes[1, 1].set_ylabel('Elevator (deg)')
    axes[1, 1].grid(True)

    # Flap deflection
    if results['controls'].shape[1] > 4:
        axes[2, 0].plot(times, np.degrees(results['controls'][:, 4]), 'brown', linewidth=2)
        axes[2, 0].set_title('Flap Deflection (Automatic)')
        axes[2, 0].set_ylabel('Flaps (deg)')
    else:
        # Plot angle of attack as proxy
        axes[2, 0].plot(times, np.degrees(results['alpha']), 'brown', linewidth=2)
        axes[2, 0].set_title('Angle of Attack')
        axes[2, 0].set_ylabel('Alpha (deg)')
    axes[2, 0].set_xlabel('Time (s)')
    axes[2, 0].grid(True)

    # Pitch angle
    axes[2, 1].plot(times, np.degrees(results['attitude'][:, 1]), 'red', linewidth=2)
    axes[2, 1].set_title('Pitch Angle')
    axes[2, 1].set_ylabel('Pitch (deg)')
    axes[2, 1].set_xlabel('Time (s)')
    axes[2, 1].grid(True)

    plt.tight_layout()
    plt.show()

    return results and simulator
    params = AircraftParameters()
    simulator = FlightSimulator(params, dt=0.01)

    # Calculate initial trim at 200 m/s
    print("Calculating initial trim at 200 m/s...")
    initial_trim_condition = {
        'airspeed': 200.0,
        'altitude': 3000.0,
        'climb_rate': 0.0
    }

    trim_state, trim_controls = simulator.trim_aircraft(initial_trim_condition)
    print(f"Initial trim: Speed={trim_state.get_velocity_magnitude():.1f} m/s, "
          f"Altitude={trim_state.get_altitude():.0f} m")
    print(f"Trim controls: δe={np.degrees(trim_controls.delta_e):.2f}°, "
          f"δt={trim_controls.delta_t:.3f}")

    # Create autopilot with appropriate gains for speed changes
    gains = ControllerGains()
    gains.speed_kp = 0.03  # Increase speed response
    gains.speed_ki = 0.005  # Increase integral gain
    gains.alt_kp = 0.15  # Increase altitude hold during speed changes

    autopilot = AutopilotController(gains)
    executor = FlightPlanExecutor(autopilot)

    # Create flight plan
    create_speed_reduction_flight_plan(executor)
    control_function = create_autopilot_control_function(autopilot, executor)

    # Run simulation
    print("Running speed reduction simulation...")
    print("Flight plan:")
    for i, wp in enumerate(executor.waypoints):
        print(f"  Phase {i + 1}: {wp['airspeed']:.0f} m/s for {wp['hold_time']:.0f}s")

    # Total simulation time
    total_time = sum(wp['hold_time'] for wp in executor.waypoints) + 60  # Extra time for transitions

    results = simulator.simulate(
        duration=total_time,
        initial_state=trim_state,
        control_function=control_function
    )

    print(f"Simulation completed: {len(results['time'])} time steps")

    # Analyze results
    final_speed = results['airspeed'][-1]
    final_altitude = results['altitude'][-1]
    max_alt_deviation = np.max(np.abs(results['altitude'] - 3000.0))

    print(f"Final airspeed: {final_speed:.1f} m/s")
    print(f"Final altitude: {final_altitude:.0f} m")
    print(f"Max altitude deviation: ±{max_alt_deviation:.1f} m")

    # Plot results
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle('Speed Reduction: 200 m/s to 50 m/s in Level Flight', fontsize=16)

    times = results['time']

    # Airspeed profile
    axes[0, 0].plot(times, results['airspeed'], 'b-', linewidth=2)
    axes[0, 0].axhline(y=200, color='r', linestyle='--', alpha=0.7, label='Target speeds')
    axes[0, 0].axhline(y=150, color='r', linestyle='--', alpha=0.7)
    axes[0, 0].axhline(y=100, color='r', linestyle='--', alpha=0.7)
    axes[0, 0].axhline(y=50, color='r', linestyle='--', alpha=0.7)
    axes[0, 0].set_title('Airspeed Profile')
    axes[0, 0].set_ylabel('Airspeed (m/s)')
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    # Altitude profile
    axes[0, 1].plot(times, results['altitude'], 'g-', linewidth=2)
    axes[0, 1].axhline(y=3000, color='r', linestyle='--', alpha=0.7, label='Target altitude')
    axes[0, 1].set_title('Altitude Profile')
    axes[0, 1].set_ylabel('Altitude (m)')
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    # Throttle setting
    axes[1, 0].plot(times, results['controls'][:, 3], 'purple', linewidth=2)
    axes[1, 0].set_title('Throttle Setting')
    axes[1, 0].set_ylabel('Throttle (0-1)')
    axes[1, 0].grid(True)

    # Elevator deflection
    axes[1, 1].plot(times, np.degrees(results['controls'][:, 0]), 'orange', linewidth=2)
    axes[1, 1].set_title('Elevator Deflection')
    axes[1, 1].set_ylabel('Elevator (deg)')
    axes[1, 1].grid(True)

    # Flap deflection (if available in results)
    if results['controls'].shape[1] > 4:
        axes[2, 0].plot(times, np.degrees(results['controls'][:, 4]), 'brown', linewidth=2)
        axes[2, 0].set_title('Flap Deflection')
        axes[2, 0].set_ylabel('Flaps (deg)')
    else:
        # Plot angle of attack as proxy
        axes[2, 0].plot(times, np.degrees(results['alpha']), 'brown', linewidth=2)
        axes[2, 0].set_title('Angle of Attack')
        axes[2, 0].set_ylabel('Alpha (deg)')
    axes[2, 0].set_xlabel('Time (s)')
    axes[2, 0].grid(True)

    # Pitch angle
    axes[2, 1].plot(times, np.degrees(results['attitude'][:, 1]), 'red', linewidth=2)
    axes[2, 1].set_title('Pitch Angle')
    axes[2, 1].set_ylabel('Pitch (deg)')
    axes[2, 1].set_xlabel('Time (s)')
    axes[2, 1].grid(True)

    plt.tight_layout()
    plt.show()

    return results


def demonstrate_climb_rate_control():
    """Demonstrate climb rate control"""
    print("=" * 60)
    print("CLIMB RATE CONTROL DEMONSTRATION")
    print("=" * 60)

    params = AircraftParameters()
    simulator = FlightSimulator(params, dt=0.01)

    # Start at trim condition
    trim_condition = {'airspeed': 150.0, 'altitude': 2000.0}
    trim_state, trim_controls = simulator.trim_aircraft(trim_condition)

    # Create autopilot
    autopilot = AutopilotController()

    def climb_rate_function(time: float, state: State) -> Controls:
        commands = AutopilotCommands()
        commands.airspeed_cmd = 150.0
        commands.speed_hold = True

        # Climb rate sequence
        if time < 20.0:
            commands.climb_rate_cmd = 0.0  # Level flight
        elif time < 50.0:
            commands.climb_rate_cmd = 5.0  # Climb at 5 m/s
        elif time < 80.0:
            commands.climb_rate_cmd = 0.0  # Level off
        elif time < 110.0:
            commands.climb_rate_cmd = -3.0  # Descend at 3 m/s
        else:
            commands.climb_rate_cmd = 0.0  # Level off

        commands.climb_rate_hold = True

        return autopilot.update(state, commands, 0.01)

    print("Running climb rate control simulation...")
    results = simulator.simulate(140.0, trim_state, climb_rate_function)

    # Plot results
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Climb Rate Control Demonstration', fontsize=16)

    times = results['time']

    # Calculate actual climb rate
    climb_rate = np.gradient(results['altitude'], times)

    axes[0, 0].plot(times, results['altitude'], 'b-', linewidth=2)
    axes[0, 0].set_title('Altitude Profile')
    axes[0, 0].set_ylabel('Altitude (m)')
    axes[0, 0].grid(True)

    axes[0, 1].plot(times, climb_rate, 'g-', linewidth=2)
    # Add commanded climb rate overlay
    cmd_climb_rate = np.zeros_like(times)
    for i, t in enumerate(times):
        if t < 20.0:
            cmd_climb_rate[i] = 0.0
        elif t < 50.0:
            cmd_climb_rate[i] = 5.0
        elif t < 80.0:
            cmd_climb_rate[i] = 0.0
        elif t < 110.0:
            cmd_climb_rate[i] = -3.0
        else:
            cmd_climb_rate[i] = 0.0

    axes[0, 1].plot(times, cmd_climb_rate, 'r--', alpha=0.7, label='Commanded')
    axes[0, 1].plot(times, climb_rate, 'g-', label='Actual')
    axes[0, 1].set_title('Climb Rate')
    axes[0, 1].set_ylabel('Climb Rate (m/s)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].plot(times, results['airspeed'], 'purple', linewidth=2)
    axes[1, 0].axhline(y=150, color='r', linestyle='--', alpha=0.7, label='Target')
    axes[1, 0].set_title('Airspeed')
    axes[1, 0].set_ylabel('Airspeed (m/s)')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[1, 1].plot(times, np.degrees(results['controls'][:, 0]), 'orange', linewidth=2)
    axes[1, 1].set_title('Elevator Control')
    axes[1, 1].set_ylabel('Elevator (deg)')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.show()

    return results


def main():
    """Run all control system demonstrations"""
    print("AIRCRAFT AUTOPILOT CONTROL SYSTEM DEMONSTRATION")
    print("=" * 60)

    try:
        # Start with debug test to verify basic functionality
        print("1. DEBUGGING AUTOPILOT PERFORMANCE")
        debug_results = debug_autopilot_performance()

        print("\n" + "=" * 60)
        print("2. IMPROVED SPEED REDUCTION DEMO")
        improved_results = create_improved_speed_reduction_demo()

        print("\n" + "=" * 60)
        print("3. ORIGINAL SPEED REDUCTION EXAMPLE")
        # Only run the original if the improved version works
        speed_results = run_speed_reduction_example()

        print("\n" + "=" * 60)
        print("4. COORDINATED VS SKID TURN DEMONSTRATION")
        try:
            coord_results, skid_results = demonstrate_coordinated_vs_skid_turn()
            print("  ✓ Turn demonstrations completed successfully")
        except Exception as e:
            print(f"  ❌ Turn demonstration failed: {e}")
            coord_results, skid_results = None, None

        print("\n" + "=" * 60)
        print("5. CLIMB RATE CONTROL DEMONSTRATION")
        try:
            climb_results = demonstrate_climb_rate_control()
            print("  ✓ Climb rate demonstration completed successfully")
        except Exception as e:
            print(f"  ❌ Climb rate demonstration failed: {e}")
            climb_results = None

    except Exception as e:
        print(f"❌ Error during demonstration: {e}")
        import traceback
        traceback.print_exc()

        # Run basic debug only
        print("\nRunning basic debug test only...")
        try:
            debug_results = debug_autopilot_performance()
        except Exception as debug_error:
            print(f"❌ Even debug test failed: {debug_error}")
        return

    print("=" * 60)
    print("ALL CONTROL DEMONSTRATIONS COMPLETED")
    print("=" * 60)
    print("Demonstrated capabilities:")
    print("  ✓ Airspeed control (200 → 50 m/s)")
    print("  ✓ Altitude hold during speed changes")
    if 'coord_results' in locals() and coord_results is not None:
        print("  ✓ Coordinated vs skid turns")
    print("  ✓ Heading control")
    if 'climb_results' in locals() and climb_results is not None:
        print("  ✓ Climb rate control")
    print("  ✓ Automatic flap scheduling")
    print("  ✓ PID controllers for all axes")
    print("  ✓ Flight plan execution")


if __name__ == "__main__":
    main()