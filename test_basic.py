"""
Basic test script to verify all modules work correctly
Run this first to ensure the simulation is working properly
"""

import numpy as np
import sys


def test_imports():
    """Test that all modules can be imported"""
    print("Testing imports...")

    modules_to_test = [
        ('aircraft_parameters', 'AircraftParameters'),
        ('state_vector', 'State, Controls'),
        ('atmosphere_model', 'Atmosphere'),
        ('aerodynamics_model', 'AerodynamicModel'),
        ('propulsion_model', 'PropulsionModel'),
        ('flight_dynamics', 'FlightDynamics'),
        ('flight_simulator', 'FlightSimulator'),
        ('control_system', 'AutopilotController, AutopilotCommands')
    ]

    success_count = 0

    for module_name, classes in modules_to_test:
        try:
            exec(f"from {module_name} import {classes}")
            print(f"  ✓ {module_name}")
            success_count += 1
        except ImportError as e:
            print(f"  ✗ {module_name}: {e}")
        except Exception as e:
            print(f"  ✗ {module_name}: Unexpected error - {e}")

    if success_count == len(modules_to_test):
        print("All imports successful!")
        return True
    else:
        print(f"Import failures: {len(modules_to_test) - success_count} modules failed")
        return False


def test_basic_functionality():
    """Test basic functionality of each component"""
    print("\nTesting basic functionality...")

    try:
        # Import what we need
        from aircraft_parameters import AircraftParameters
        from state_vector import State, Controls
        from atmosphere_model import Atmosphere
        from aerodynamics_model import AerodynamicModel
        from propulsion_model import PropulsionModel
        from flight_dynamics import FlightDynamics

        # Test aircraft parameters
        params = AircraftParameters()
        print(f"  ✓ Aircraft mass: {params.mass} kg")

        # Test state and controls
        state = State()
        state.u = 100.0
        state.z = -3000.0
        controls = Controls()
        controls.delta_t = 0.5
        print(f"  ✓ State velocity: {state.get_velocity_magnitude():.1f} m/s")
        print(f"  ✓ Controls array shape: {controls.to_array().shape}")

        # Test atmosphere
        atm = Atmosphere()
        rho = atm.get_density(3000.0)
        print(f"  ✓ Density at 3000m: {rho:.4f} kg/m³")

        # Test aerodynamics
        aero = AerodynamicModel(params)
        derivatives = aero.get_stability_derivatives()
        print(f"  ✓ Number of derivatives: {len(derivatives)}")
        print(f"  ✓ Has flap derivatives: {'CLdf' in derivatives}")

        # Test propulsion
        prop = PropulsionModel(params)
        thrust = prop.calculate_thrust(controls, 3000.0, 0.3, 268.15)
        print(f"  ✓ Thrust at altitude: {thrust:.0f} N")

        # Test flight dynamics
        dynamics = FlightDynamics(params)
        air_data = dynamics.calculate_air_data(state)
        print(f"  ✓ Air data keys: {len(air_data)} parameters")

        # Test equations of motion
        state_dot = dynamics.equations_of_motion(state, controls)
        print(f"  ✓ State derivatives computed")

        print("Basic functionality tests passed!")
        return True

    except Exception as e:
        print(f"  ✗ Functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_simple_simulation():
    """Test a very short simulation"""
    print("\nTesting simple simulation...")

    try:
        from aircraft_parameters import AircraftParameters
        from flight_simulator import FlightSimulator
        from state_vector import State, Controls

        # Create simulator
        params = AircraftParameters()
        simulator = FlightSimulator(params, dt=0.1)  # Large timestep for speed

        # Simple initial condition
        initial_state = State()
        initial_state.u = 150.0  # 150 m/s forward
        initial_state.z = -3000.0  # 3000m altitude

        # Simple control function
        def simple_control(time, state):
            controls = Controls()
            controls.delta_t = 0.5  # 50% throttle
            return controls

        # Run very short simulation
        print("  Running 5-second simulation...")
        results = simulator.simulate(5.0, initial_state, simple_control)

        print(f"  ✓ Simulation completed with {len(results['time'])} steps")
        print(f"  ✓ Final altitude: {results['altitude'][-1]:.0f} m")
        print(f"  ✓ Final airspeed: {results['airspeed'][-1]:.1f} m/s")

        return True

    except Exception as e:
        print(f"  ✗ Simple simulation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_trim_calculation():
    """Test trim calculation"""
    print("\nTesting trim calculation...")

    try:
        from aircraft_parameters import AircraftParameters
        from flight_simulator import FlightSimulator

        params = AircraftParameters()
        simulator = FlightSimulator(params)

        # Simple trim condition
        trim_condition = {
            'airspeed': 150.0,
            'altitude': 3000.0
        }

        print("  Calculating trim...")
        trim_state, trim_controls = simulator.trim_aircraft(trim_condition)

        print(f"  ✓ Trim airspeed: {trim_state.get_velocity_magnitude():.1f} m/s")
        print(f"  ✓ Trim altitude: {trim_state.get_altitude():.0f} m")
        print(f"  ✓ Trim throttle: {trim_controls.delta_t:.3f}")
        print(f"  ✓ Trim elevator: {np.degrees(trim_controls.delta_e):.2f}°")
        print(f"  ✓ Trim flaps: {np.degrees(trim_controls.delta_f):.2f}°")

        return True

    except Exception as e:
        print(f"  ✗ Trim calculation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_autopilot():
    """Test basic autopilot functionality"""
    print("\nTesting autopilot...")

    try:
        from control_system import AutopilotController, AutopilotCommands
        from state_vector import State, Controls

        # Create autopilot
        autopilot = AutopilotController()

        # Test state
        state = State()
        state.u = 150.0
        state.z = -3000.0

        # Test commands
        commands = AutopilotCommands()
        commands.altitude_cmd = 3500.0
        commands.airspeed_cmd = 160.0
        commands.altitude_hold = True
        commands.speed_hold = True

        # Update autopilot
        controls = autopilot.update(state, commands, 0.01)

        print(f"  ✓ Autopilot elevator: {np.degrees(controls.delta_e):.2f}°")
        print(f"  ✓ Autopilot throttle: {controls.delta_t:.3f}")
        print(f"  ✓ Autopilot flaps: {np.degrees(controls.delta_f):.1f}°")

        return True

    except Exception as e:
        print(f"  ✗ Autopilot test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_control_surface_integration():
    """Test that all 5 control surfaces work properly"""
    print("\nTesting control surface integration...")

    try:
        from state_vector import Controls
        import numpy as np

        # Test control creation and manipulation
        controls = Controls()
        controls.delta_e = np.radians(5.0)  # 5° elevator
        controls.delta_r = np.radians(-2.0)  # -2° rudder
        controls.delta_a = np.radians(3.0)  # 3° aileron
        controls.delta_t = 0.75  # 75% throttle
        controls.delta_f = np.radians(10.0)  # 10° flaps

        # Test array conversion
        control_array = controls.to_array()
        print(f"  ✓ Control array length: {len(control_array)}")

        # Test reconstruction
        controls2 = Controls.from_array(control_array)
        print(f"  ✓ Reconstructed elevator: {np.degrees(controls2.delta_e):.1f}°")
        print(f"  ✓ Reconstructed flaps: {np.degrees(controls2.delta_f):.1f}°")

        # Test control limits
        controls.clip_controls()
        print(f"  ✓ Controls clipped successfully")

        # Test copy functionality
        controls3 = controls.copy()
        print(f"  ✓ Control copy successful")

        return True

    except Exception as e:
        print(f"  ✗ Control surface test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all basic tests"""
    print("=" * 60)
    print("BASIC FUNCTIONALITY TEST SUITE")
    print("=" * 60)

    tests = [
        ("Module Imports", test_imports),
        ("Basic Functionality", test_basic_functionality),
        ("Control Surface Integration", test_control_surface_integration),
        ("Simple Simulation", test_simple_simulation),
        ("Trim Calculation", test_trim_calculation),
        ("Autopilot System", test_autopilot)
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        print(f"\n--- {test_name} ---")
        if test_func():
            passed += 1
            print(f"✅ {test_name} PASSED")
        else:
            print(f"❌ {test_name} FAILED")
        print("-" * 40)

    print("\n" + "=" * 60)
    print(f"TEST RESULTS: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests PASSED! The simulation is ready to use.")
        print("\nYou can now run:")
        print("  - python main_example.py          (full demonstration)")
        print("  - python speed_reduction_example.py  (speed reduction demo)")
    else:
        print("❌ Some tests FAILED. Please check the error messages above.")
        print("\nCommon issues:")
        print("  - Missing required packages: pip install -r requirements.txt")
        print("  - Python path issues: ensure all .py files are in same directory")
        print("  - Python version: requires Python 3.6+")

    print("=" * 60)

    return passed == total


if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)