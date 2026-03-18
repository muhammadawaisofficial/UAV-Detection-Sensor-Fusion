# quick demo script for sensor fusion
#   python demo.py --interactive            # enter values manually one by one

import argparse
import os
import sys
import datetime
import time
from pathlib import Path

# make sure we can import from same folder
sys.path.insert(0, str(Path(__file__).parent))

from fusion_engine import DroneDecisionFusion, SensorInput, FusionResult
from sensor_simulator import SensorSimulator, get_test_scenarios

from colorama import Fore, Style, init as colorama_init
colorama_init(autoreset=True)


# -------------------------------------------------------
# Display helpers
# -------------------------------------------------------

def _bar(val, width=20):
    """Simple ASCII progress bar"""
    if val is None:
        return "[" + "-" * width + "] N/A"
    filled = int(round(val * width))
    bar = "#" * filled + "." * (width - filled)
    return f"[{bar}] {val:.3f}"

def _decision_color(decision):
    if decision == "Drone Present":
        return Fore.RED + Style.BRIGHT + decision + Style.RESET_ALL
    elif decision == "No Drone":
        return Fore.GREEN + Style.BRIGHT + decision + Style.RESET_ALL
    else:
        return Fore.YELLOW + Style.BRIGHT + decision + Style.RESET_ALL

def _conf_color(val):
    if val is None:
        return Style.DIM + "N/A" + Style.RESET_ALL
    if val >= 0.65:
        return Fore.RED + f"{val:.3f}" + Style.RESET_ALL
    elif val >= 0.40:
        return Fore.YELLOW + f"{val:.3f}" + Style.RESET_ALL
    else:
        return Fore.GREEN + f"{val:.3f}" + Style.RESET_ALL

def print_header():
    print()
    print(Fore.CYAN + Style.BRIGHT + "--- Sensor Fusion Demo ---" + Style.RESET_ALL)
    print()

def print_result(result, scenario_name="", actual=None):
    print(Fore.CYAN + "  " + "-" * 61 + Style.RESET_ALL)
    if scenario_name:
        print(f"  {Style.BRIGHT}Scenario : {Style.RESET_ALL}{scenario_name}")
    if actual is not None:
        truth = (Fore.RED + "YES (drone was flying)" if actual else Fore.GREEN + "NO (area was clear)") + Style.RESET_ALL
        print(f"  {Style.BRIGHT}Ground truth : {Style.RESET_ALL}{truth}")
    print()

    print(f"  {'Radar   confidence':20s}: {_conf_color(result.radar_conf)}  {_bar(result.radar_conf)}")
    print(f"  {'Optical confidence':20s}: {_conf_color(result.optical_conf)}  {_bar(result.optical_conf)}")
    print(f"  {'Acoustic confidence':20s}: {_conf_color(result.acoustic_conf)}  {_bar(result.acoustic_conf)}")
    print()
    print(f"  {'Fused score':20s}: {Style.BRIGHT}{result.fused_score:.4f}{Style.RESET_ALL}  {_bar(result.fused_score)}")
    print(f"  {'Decision confidence':20s}: {result.confidence_level}")
    print(f"  {'Active sensors':20s}: {result.active_sensors}/3")
    print()
    print(f"  Final decision: {_decision_color(result.decision)}")
    print()


def save_log(results_list, log_path):
    """Saves a plain-text log of all scenario results"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "w") as f:
        f.write("=" * 65 + "\n")
        f.write("  MULTI-SENSOR DRONE DETECTION - FUSION LOG\n")
        f.write(f"  Generated: {timestamp}\n")
        f.write("=" * 65 + "\n\n")

        for entry in results_list:
            result: FusionResult = entry["result"]
            f.write(f"  Scenario    : {entry.get('name', 'Custom')}\n")
            if "actual" in entry:
                f.write(f"  Ground truth: {'Drone Present' if entry['actual'] else 'No Drone'}\n")
            f.write(f"  Radar confidence   : {result.radar_conf if result.radar_conf is not None else 'N/A'}\n")
            f.write(f"  Optical confidence : {result.optical_conf if result.optical_conf is not None else 'N/A'}\n")
            f.write(f"  Acoustic confidence: {result.acoustic_conf if result.acoustic_conf is not None else 'N/A'}\n")
            f.write(f"  Fused score        : {result.fused_score:.4f}\n")
            f.write(f"  Final decision     : {result.decision}\n")
            f.write(f"  Decision confidence: {result.confidence_level}\n")

            if "actual" in entry:
                predicted_present = result.decision == "Drone Present"
                actual_present = entry["actual"]
                if result.decision == "Uncertain":
                    verdict = "UNCERTAIN (needs human review)"
                elif predicted_present == actual_present:
                    verdict = "CORRECT"
                else:
                    verdict = "INCORRECT"
                f.write(f"  Verdict            : {verdict}\n")

            f.write("\n" + "-" * 65 + "\n\n")

        # summary stats
        decisions = [e["result"].decision for e in results_list]
        f.write("  SUMMARY\n")
        f.write(f"  Total scenarios run : {len(results_list)}\n")
        f.write(f"  Drone Present       : {decisions.count('Drone Present')}\n")
        f.write(f"  No Drone            : {decisions.count('No Drone')}\n")
        f.write(f"  Uncertain           : {decisions.count('Uncertain')}\n")
    print(f"  Log saved to: {log_path}")


# -------------------------------------------------------
# Main
# -------------------------------------------------------

def run_predefined_scenarios(engine, simulator, scenario_filter=None):
    scenarios = get_test_scenarios()
    if scenario_filter is not None:
        idx = scenario_filter - 1
        if 0 <= idx < len(scenarios):
            scenarios = [scenarios[idx]]
        else:
            print(f"Warning: Scenario {scenario_filter} out of range, running all.")

    log_entries = []
    for sc in scenarios:
        readings = simulator.simulate(sc)
        sensor_in = SensorInput(
            radar=readings["radar"],
            optical=readings["optical"],
            acoustic=readings["acoustic"],
        )
        result = engine.decide(sensor_in)
        print_result(result, scenario_name=sc.name, actual=sc.drone_actually_present)
        time.sleep(0.3)  # slight pause so output is readable
        log_entries.append({"name": sc.name, "result": result, "actual": sc.drone_actually_present})

    return log_entries


def run_single(engine, radar, optical, acoustic):
    sensor_in = SensorInput(radar=radar, optical=optical, acoustic=acoustic)
    result = engine.decide(sensor_in)
    print_result(result, scenario_name="Custom Input")
    return [{"name": "Custom Input", "result": result}]


def run_interactive(engine):
    print("  Enter sensor confidence values (0.0–1.0). Press Enter to skip a sensor (offline).\n")
    log_entries = []

    while True:
        def get_val(prompt):
            while True:
                raw = input(f"    {prompt}: ").strip()
                if raw == "":
                    return None
                try:
                    v = float(raw)
                    if 0.0 <= v <= 1.0:
                        return v
                    print("    Must be between 0.0 and 1.0")
                except ValueError:
                    print("    Invalid number")

        radar_val = get_val("Radar confidence   [or Enter to skip]")
        optical_val = get_val("Optical confidence [or Enter to skip]")
        acoustic_val = get_val("Acoustic confidence[or Enter to skip]")

        sensor_in = SensorInput(radar=radar_val, optical=optical_val, acoustic=acoustic_val)
        result = engine.decide(sensor_in)
        print_result(result, scenario_name="Interactive Input")
        log_entries.append({"name": "Interactive", "result": result})

        again = input("  Run another? [y/N]: ").strip().lower()
        if again != "y":
            break

    return log_entries


def main():
    parser = argparse.ArgumentParser(
        description="Multi-sensor drone fusion demo",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--radar", type=float, default=None, help="Radar confidence (0–1)")
    parser.add_argument("--optical", type=float, default=None, help="Optical confidence (0–1)")
    parser.add_argument("--acoustic", type=float, default=None, help="Acoustic confidence (0–1)")
    parser.add_argument("--scenario", type=int, default=None,
                        help="Run only a specific scenario number (1–6)")
    parser.add_argument("--interactive", action="store_true",
                        help="Manually enter sensor values interactively")
    parser.add_argument("--no-log", action="store_true",
                        help="Don't save results to log file")
    parser.add_argument("--present-thresh", type=float, default=0.60,
                        help="Fused score threshold for 'Drone Present' (default: 0.60)")
    parser.add_argument("--no-drone-thresh", type=float, default=0.35,
                        help="Fused score threshold for 'No Drone' (default: 0.35)")

    args = parser.parse_args()

    print_header()

    engine = DroneDecisionFusion(
        present_threshold=args.present_thresh,
        no_drone_threshold=args.no_drone_thresh,
    )
    simulator = SensorSimulator()

    if args.interactive:
        log_entries = run_interactive(engine)

    elif args.radar is not None or args.optical is not None or args.acoustic is not None:
        # custom single reading passed via CLI flags
        log_entries = run_single(
            engine,
            radar=args.radar,
            optical=args.optical,
            acoustic=args.acoustic,
        )

    else:
        # default: run all built-in scenarios
        print(f"  Running {len(get_test_scenarios())} test scenarios...\n")
        log_entries = run_predefined_scenarios(engine, simulator, scenario_filter=args.scenario)

    if not args.no_log and log_entries:
        log_path = Path(__file__).parent / "results" / "fusion_log.txt"
        save_log(log_entries, log_path)


if __name__ == "__main__":
    main()
