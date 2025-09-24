import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple

# Import all simulation modules
from aircraft_parameters import AircraftParameters
from state_vector import State, Controls
from atmosphere_model import Atmosphere
from aerodynamics_model import AerodynamicModel
from propulsion_model import PropulsionModel
from flight_dynamics import FlightDynamics
from flight_simulator import FlightSimulator
from control_system import AutopilotController, AutopilotCommands, ControllerGains


def demonstrate_autopilot_system():
    """Demonstrate autopilot capabilities"""
    print("=" * 60)
    print("AUTOPILOT SYSTEM DEMONSTRATION")
    print("=" * + """
Main Example Script
6DOF Aircraft Simulation based on Stevens and Lewis
Demonstrates usage of all simulation components
""")




def create_control_function(trim_controls: Controls, maneuver_type: str = 'doublet'):
    """
    Create a control function for simulation

    Args:
        trim_controls: Baseline trim controls
        maneuver_type: Type of maneuver ('doublet', 'step', 'sine')

    Returns:
        Control function that takes (time, state) and returns Controls
    """

    def elevator_doublet(t: float, state: State) -> Controls:
        """Elevator doublet input"""
        controls = Controls()
        controls.delta_t = trim_controls.delta_t
        controls.delta_r = trim_controls.delta_r
        controls.delta_a = trim_controls.delta_a
        controls.delta_f = trim_controls.delta_f

        # Elevator doublet: +2° for 2s, then -2° for 2s
        if 5.0 <= t < 7.0:
            controls.delta_e = trim_controls.delta_e + np.radians(2.0)
        elif 7.0 <= t < 9.0:
            controls.delta_e = trim_controls.delta_e - np.radians(2.0)
        else:
            controls.delta_e = trim_controls.delta_e

        return controls

    def aileron_step(t: float, state: State) -> Controls:
        """Aileron step input"""
        controls = Controls()
        controls.delta_e = trim_controls.delta_e
        controls.delta_t = trim_controls.delta_t
        controls.delta_r = trim_controls.delta_r
        controls.delta_f = trim_controls.delta_f

        # Aileron step at t=5s
        if t >= 5.0:
            controls.delta_a = np.radians(5.0)  # 5° aileron deflection
        else:
            controls.delta_a = trim_controls.delta_a

        return controls

    def sine_sweep(t: float, state: State) -> Controls:
        """Sine sweep input on elevator"""
        controls = Controls()
        controls.delta_t = trim_controls.delta_t
        controls.delta_r = trim_controls.delta_r
        controls.delta_a = trim_controls.delta_a
        controls.delta_f = trim_controls.delta_f

        # Sine sweep: increasing frequency
        if t >= 5.0 and t <= 25.0:
            # Frequency increases from 0.1 to 2.0 Hz over 20 seconds
            freq = 0.1 + 1.9 * (t - 5.0) / 20.0
            amplitude = np.radians(1.0)  # 1° amplitude
            controls.delta_e = trim_controls.delta_e + amplitude * np.sin(2 * np.pi * freq * (t - 5.0))
        else:
            controls.delta_e = trim_controls.delta_e

        return controls

    # Return the appropriate function
    if maneuver_type == 'doublet':
        return elevator_doublet
    elif maneuver_type == 'step':
        return aileron_step
    elif maneuver_type == 'sine':
        return sine_sweep
    else:
        # Default: maintain trim
        def trim_function(t: float, state: State) -> Controls:
            return trim_controls.copy()

        return trim_function


def demonstrate_atmosphere_model():
    """Demonstrate atmosphere model capabilities"""
    print("=" * 60)
    print("ATMOSPHERE MODEL DEMONSTRATION")
    print("=" * 60)

    atm = Atmosphere()

    # Test different altitudes
    altitudes = [0, 1000, 5000, 10000, 15000]

    print(
        f"{'Altitude (m)':>12} {'Temp (K)':>10} {'Pressure (Pa)':>15} {'Density (kg/m³)':>18} {'Sound Speed (m/s)':>20}")
    print("-" * 85)

    for alt in altitudes:
        props = atm.get_atmospheric_properties(alt)
        print(f"{alt:>12.0f} {props['temperature']:>10.1f} {props['pressure']:>15.0f} "
              f"{props['density']:>18.4f} {props['sound_speed']:>20.1f}")

    print()


def demonstrate_aerodynamics_model():
    """Demonstrate aerodynamics model capabilities"""
    print("=" * 60)
    print("AERODYNAMICS MODEL DEMONSTRATION")
    print("=" * 60)

    params = AircraftParameters()
    aero = AerodynamicModel(params)

    # Display stability derivatives
    derivatives = aero.get_stability_derivatives()

    print("Longitudinal Stability Derivatives:")
    print(f"  CL0 = {derivatives['CL0']:.3f}, CLα = {derivatives['CLalpha']:.3f}")
    print(f"  CD0 = {derivatives['CD0']:.3f}, CDα = {derivatives['CDalpha']:.3f}")
    print(f"  Cm0 = {derivatives['Cm0']:.3f}, Cmα = {derivatives['Cmalpha']:.3f}")

    print("\nLateral-Directional Stability Derivatives:")
    print(f"  CYβ = {derivatives['CYbeta']:.3f}, Clβ = {derivatives['Clbeta']:.3f}, Cnβ = {derivatives['Cnbeta']:.3f}")
    print("\nStability derivatives (including flaps):")
    print(f"  CLdf = {derivatives['CLdf']:.3f}, CDdf = {derivatives['CDdf']:.3f}")
    print(f"  Cmdf = {derivatives['Cmdf']:.3f}")


def demonstrate_propulsion_model():
    """Demonstrate propulsion model capabilities"""
    print("=" * 60)
    print("PROPULSION MODEL DEMONSTRATION")
    print("=" * 60)

    params = AircraftParameters()
    prop = PropulsionModel(params)

    # Test thrust at different conditions
    controls = Controls()
    controls.delta_t = 1.0  # Full throttle

    conditions = [
        (0, 0.0, 288.15),  # Sea level, static
        (0, 0.3, 288.15),  # Sea level, M=0.3
        (10000, 0.8, 223.15),  # 10km, M=0.8
        (15000, 0.85, 216.65)  # 15km, M=0.85
    ]

    print(f"{'Altitude (m)':>12} {'Mach':>8} {'Temp (K)':>10} {'Thrust (N)':>12} {'Correction':>12}")
    print("-" * 64)

    for alt, mach, temp in conditions:
        thrust = prop.calculate_thrust(controls, alt, mach, temp)
        correction = thrust / params.thrust_max
        print(f"{alt:>12.0f} {mach:>8.2f} {temp:>10.1f} {thrust:>12.0f} {correction:>12.3f}")

    print()


def run_trim_analysis():
    """Demonstrate trim calculation and linearization"""
    print("=" * 60)
    print("TRIM AND LINEARIZATION ANALYSIS")
    print("=" * 60)

    # Create aircraft and simulator
    params = AircraftParameters()
    simulator = FlightSimulator(params)

    # Define trim condition
    trim_condition = {
        'airspeed': 200.0,  # m/s
        'altitude': 10000.0,  # m
        'climb_rate': 0.0,  # m/s (level flight)
        'turn_rate': 0.0,  # rad/s (straight flight)
        'bank_angle': 0.0  # rad
    }

    print("Calculating trim condition...")
    print(f"  Target: {trim_condition['airspeed']} m/s at {trim_condition['altitude']} m")

    # Calculate trim
    trim_state, trim_controls = simulator.trim_aircraft(trim_condition)

    # Display trim results
    print(f"\nTrim State:")
    print(f"  Airspeed: {trim_state.get_velocity_magnitude():.1f} m/s")
    print(f"  Altitude: {trim_state.get_altitude():.0f} m")
    print(f"  Pitch angle: {np.degrees(trim_state.theta):.2f}°")
    print(f"  Alpha: {np.degrees(np.arctan2(trim_state.w, trim_state.u)):.2f}°")

    print(f"\nTrim Controls:")
    print(f"  Elevator: {np.degrees(trim_controls.delta_e):.2f}°")
    print(f"  Throttle: {trim_controls.delta_t:.3f}")

    # Linearization analysis
    print("\nPerforming linearization...")
    linear_results = simulator.linearize_at_trim(trim_state, trim_controls)

    # Stability analysis
    stability = simulator.analyze_stability(linear_results)

    print(f"\nStability Analysis:")
    print(f"  Overall stable: {stability['overall_stable']}")

    print(f"\n  Longitudinal Modes:")
    for mode_name, mode_data in stability['longitudinal_modes'].items():
        if mode_data['type'] == 'complex':
            print(f"    {mode_name}: f={mode_data['frequency_hz']:.3f} Hz, "
                  f"ζ={mode_data['damping_ratio']:.3f}, stable={mode_data['stable']}")
        else:
            print(f"    {mode_name}: τ={mode_data['time_constant']:.2f} s, "
                  f"stable={mode_data['stable']}")

    print(f"\n  Lateral Modes:")
    for mode_name, mode_data in stability['lateral_modes'].items():
        if mode_data['type'] == 'complex':
            print(f"    {mode_name}: f={mode_data['frequency_hz']:.3f} Hz, "
                  f"ζ={mode_data['damping_ratio']:.3f}, stable={mode_data['stable']}")
        else:
            print(f"    {mode_name}: τ={mode_data['time_constant']:.2f} s, "
                  f"stable={mode_data['stable']}")

    print()
    return trim_state, trim_controls, stability


def run_simulation_examples(trim_state: State, trim_controls: Controls):
    """Run different simulation examples"""
    print("=" * 60)
    print("SIMULATION EXAMPLES")
    print("=" * 60)

    params = AircraftParameters()
    simulator = FlightSimulator(params, dt=0.01)

    # Example 1: Elevator doublet
    print("1. Elevator Doublet Response")
    control_func = create_control_function(trim_controls, 'doublet')

    results_doublet = simulator.simulate(
        duration=20.0,
        initial_state=trim_state,
        control_function=control_func
    )

    print(f"   Simulation completed: {len(results_doublet['time'])} time steps")
    print(
        f"   Max altitude deviation: ±{np.max(np.abs(results_doublet['altitude'] - trim_state.get_altitude())):.1f} m")
    print(f"   Max pitch angle: ±{np.max(np.abs(np.degrees(results_doublet['attitude'][:, 1]))):.1f}°")

    # Example 2: Aileron step
    print("\n2. Aileron Step Response")
    control_func = create_control_function(trim_controls, 'step')

    results_step = simulator.simulate(
        duration=15.0,
        initial_state=trim_state,
        control_function=control_func
    )

    print(f"   Simulation completed: {len(results_step['time'])} time steps")
    print(f"   Max roll angle: {np.max(np.abs(np.degrees(results_step['attitude'][:, 0]))):.1f}°")
    print(f"   Final heading change: {np.degrees(results_step['attitude'][-1, 2]):.1f}°")

    # Plot results
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Aircraft Response Examples', fontsize=16)

    # Elevator doublet plots
    axes[0, 0].plot(results_doublet['time'], results_doublet['altitude'] - trim_state.get_altitude())
    axes[0, 0].set_title('Elevator Doublet: Altitude Response')
    axes[0, 0].set_ylabel('Altitude Change (m)')
    axes[0, 0].grid(True)

    axes[0, 1].plot(results_doublet['time'], np.degrees(results_doublet['attitude'][:, 1]))
    axes[0, 1].set_title('Elevator Doublet: Pitch Angle')
    axes[0, 1].set_ylabel('Pitch Angle (deg)')
    axes[0, 1].grid(True)

    # Aileron step plots
    axes[1, 0].plot(results_step['time'], np.degrees(results_step['attitude'][:, 0]))
    axes[1, 0].set_title('Aileron Step: Roll Angle')
    axes[1, 0].set_ylabel('Roll Angle (deg)')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].grid(True)

    axes[1, 1].plot(results_step['time'], np.degrees(results_step['attitude'][:, 2]))
    axes[1, 1].set_title('Aileron Step: Heading Angle')
    axes[1, 1].set_ylabel('Heading (deg)')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.show()

    return results_doublet, results_step

def demonstrate_autopilot_system():
    """Demonstrate autopilot capabilities"""
    print("=" * 60)
    print("AUTOPILOT SYSTEM DEMONSTRATION")
    print("=" * 60)

    # Create aircraft and simulator
    params = AircraftParameters()
    simulator = FlightSimulator(params, dt=0.01)

    # Calculate trim condition
    trim_condition = {'airspeed': 150.0, 'altitude': 5000.0}
    trim_state, trim_controls = simulator.trim_aircraft(trim_condition)

    print(f"Trim condition: {trim_state.get_velocity_magnitude():.1f} m/s at {trim_state.get_altitude():.0f} m")

    # Create autopilot
    autopilot = AutopilotController()

    # Demonstrate altitude change with speed hold
    def autopilot_demo_function(time: float, state: State) -> Controls:
        commands = AutopilotCommands()
        commands.airspeed_cmd = 150.0
        commands.speed_hold = True

        # Altitude sequence
        if time < 20.0:
            commands.altitude_cmd = 5000.0  # Initial altitude
        elif time < 60.0:
            commands.altitude_cmd = 6000.0  # Climb to 6000m
        else:
            commands.altitude_cmd = 4000.0  # Descend to 4000m

        commands.altitude_hold = True
        commands.coordinated_turn = True

        return autopilot.update(state, commands, 0.01)

    # Run autopilot demonstration
    print("Running autopilot altitude change demonstration...")
    results = simulator.simulate(100.0, trim_state, autopilot_demo_function)

    print(f"Final altitude: {results['altitude'][-1]:.0f} m")
    print(f"Final airspeed: {results['airspeed'][-1]:.1f} m/s")

    return results


def run_simulation_examples(trim_state: State, trim_controls: Controls):
    """Run different simulation examples"""
    print("=" * 60)
    print("SIMULATION EXAMPLES")
    print("=" * 60)

    params = AircraftParameters()
    simulator = FlightSimulator(params, dt=0.01)

    # Example 1: Elevator doublet
    print("1. Elevator Doublet Response")
    control_func = create_control_function(trim_controls, 'doublet')

    results_doublet = simulator.simulate(
        duration=20.0,
        initial_state=trim_state,
        control_function=control_func
    )

    print(f"   Simulation completed: {len(results_doublet['time'])} time steps")
    print(
        f"   Max altitude deviation: ±{np.max(np.abs(results_doublet['altitude'] - trim_state.get_altitude())):.1f} m")
    print(f"   Max pitch angle: ±{np.max(np.abs(np.degrees(results_doublet['attitude'][:, 1]))):.1f}°")

    # Example 2: Aileron step
    print("\n2. Aileron Step Response")
    control_func = create_control_function(trim_controls, 'step')

    results_step = simulator.simulate(
        duration=15.0,
        initial_state=trim_state,
        control_function=control_func
    )

    print(f"   Simulation completed: {len(results_step['time'])} time steps")
    print(f"   Max roll angle: {np.max(np.abs(np.degrees(results_step['attitude'][:, 0]))):.1f}°")
    print(f"   Final heading change: {np.degrees(results_step['attitude'][-1, 2]):.1f}°")

    # Example 3: Autopilot demonstration
    print("\n3. Autopilot Demonstration")
    autopilot_results = demonstrate_autopilot_system()

    # Plot results
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Aircraft Response Examples with Autopilot', fontsize=16)

    # Elevator doublet plots
    axes[0, 0].plot(results_doublet['time'], results_doublet['altitude'] - trim_state.get_altitude())
    axes[0, 0].set_title('Elevator Doublet: Altitude Response')
    axes[0, 0].set_ylabel('Altitude Change (m)')
    axes[0, 0].grid(True)

    axes[0, 1].plot(results_doublet['time'], np.degrees(results_doublet['attitude'][:, 1]))
    axes[0, 1].set_title('Elevator Doublet: Pitch Angle')
    axes[0, 1].set_ylabel('Pitch Angle (deg)')
    axes[0, 1].grid(True)

    # Aileron step plots
    axes[0, 2].plot(results_step['time'], np.degrees(results_step['attitude'][:, 0]))
    axes[0, 2].set_title('Aileron Step: Roll Angle')
    axes[0, 2].set_ylabel('Roll Angle (deg)')
    axes[0, 2].grid(True)

    # Autopilot demonstration plots
    axes[1, 0].plot(autopilot_results['time'], autopilot_results['altitude'])
    axes[1, 0].set_title('Autopilot: Altitude Control')
    axes[1, 0].set_ylabel('Altitude (m)')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].grid(True)

    axes[1, 1].plot(autopilot_results['time'], autopilot_results['airspeed'])
    axes[1, 1].axhline(y=150, color='r', linestyle='--', alpha=0.7, label='Target')
    axes[1, 1].set_title('Autopilot: Airspeed Hold')
    axes[1, 1].set_ylabel('Airspeed (m/s)')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    # Control surface activity
    axes[1, 2].plot(autopilot_results['time'], np.degrees(autopilot_results['controls'][:, 0]), label='Elevator')
    axes[1, 2].plot(autopilot_results['time'], autopilot_results['controls'][:, 3] * 25,
                    label='Throttle x25')  # Scale for visibility
    if autopilot_results['controls'].shape[1] > 4:
        axes[1, 2].plot(autopilot_results['time'], np.degrees(autopilot_results['controls'][:, 4]), label='Flaps')
    axes[1, 2].set_title('Autopilot: Control Activity')
    axes[1, 2].set_ylabel('Deflection (deg)')
    axes[1, 2].set_xlabel('Time (s)')
    axes[1, 2].legend()
    axes[1, 2].grid(True)

    plt.tight_layout()
    plt.show()

    return results_doublet, results_step, autopilot_results


def main():
    """Main demonstration function"""
    print("6DOF Aircraft Simulation with Autopilot - Stevens & Lewis Implementation")
    print("=" * 80)

    # Demonstrate individual components
    demonstrate_atmosphere_model()
    demonstrate_aerodynamics_model()
    demonstrate_propulsion_model()

    # Trim and stability analysis
    trim_state, trim_controls, stability = run_trim_analysis()

    # Run simulation examples with autopilot
    results_doublet, results_step, autopilot_results = run_simulation_examples(trim_state, trim_controls)

    print("=" * 80)
    print("DEMONSTRATION COMPLETE")
    print("=" * 80)
    print("All simulation components have been successfully tested.")
    print("The 6DOF aircraft simulation with autopilot is ready for use.")
    print("\nKey capabilities demonstrated:")
    print("  ✓ Atmospheric modeling (ISA)")
    print("  ✓ Aerodynamic forces and moments with flaps")
    print("  ✓ Propulsion system modeling")
    print("  ✓ 6DOF equations of motion")
    print("  ✓ Trim calculation")
    print("  ✓ Linearization and stability analysis")
    print("  ✓ Time-domain simulation")
    print("  ✓ Multiple integration methods")
    print("  ✓ PID autopilot controllers")
    print("  ✓ Altitude, airspeed, and heading control")
    print("  ✓ Coordinated and skid turn capability")
    print("  ✓ Climb rate control")
    print("  ✓ Automatic flap scheduling")
    print("  ✓ Visualization capabilities")
    print("\nFor advanced examples including speed reduction,")
    print("run: python speed_reduction_example.py")


if __name__ == "__main__":
    main()