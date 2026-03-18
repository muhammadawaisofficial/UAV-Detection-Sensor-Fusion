# fakes sensor readings for testing
# radar is pretty stable, optical dies in dark/fog, acoustic is just noisy.

import random
import math
from dataclasses import dataclass


@dataclass
class SimulationScenario:
    name = ""
    description = ""
    drone_actually_present = False
    lighting = "day"           # "day" | "night" | "twilight"
    weather = "clear"          # "clear" | "rain" | "fog"
    ambient_noise = "quiet"    # "quiet" | "moderate" | "loud"
    radar_blocked = False      # e.g., terrain masking
    seed = None  # for reproducibility


class SensorSimulator:

    def _clip(self, val):
        return max(0.0, min(1.0, val))

    def _noisy(self, base, std, seed_offset=0):
        """Returns base + gaussian noise, clipped to [0,1]"""
        return self._clip(base + random.gauss(0, std))

    def simulate(self, scenario):
        if scenario.seed is not None:
            random.seed(scenario.seed)

        present = scenario.drone_actually_present

        # -------------------------------------------------------
        # RADAR sensor model
        # -------------------------------------------------------
        if scenario.radar_blocked:
            radar_conf = self._noisy(0.08, 0.05)   # blocked - mostly noise
        elif present:
            base = 0.88
            # radar is not strongly affected by weather/light
            if scenario.weather == "rain":    base -= 0.06
            elif scenario.weather == "fog":   base -= 0.03
            radar_conf = self._noisy(base, 0.05)
        else:
            radar_conf = self._noisy(0.10, 0.04)   # low false alarm rate

        # -------------------------------------------------------
        # OPTICAL sensor model
        # -------------------------------------------------------
        if present:
            base = 0.85
            if scenario.lighting == "night":       base = 0.20  # camera is basically blind
            elif scenario.lighting == "twilight":  base = 0.58
            if scenario.weather == "fog":          base -= 0.15
            elif scenario.weather == "rain":       base -= 0.08
            optical_conf = self._noisy(base, 0.06)
        else:
            optical_conf = self._noisy(0.08, 0.05)

        # -------------------------------------------------------
        # ACOUSTIC sensor model
        # -------------------------------------------------------
        if present:
            base = 0.72
            if scenario.ambient_noise == "loud":      base = 0.28  # drone motor drowned out
            elif scenario.ambient_noise == "moderate": base = 0.55
            # rain adds background noise too
            if scenario.weather == "rain":             base -= 0.10
            acoustic_conf = self._noisy(base, 0.08)
        else:
            if scenario.ambient_noise == "loud":
                acoustic_conf = self._noisy(0.35, 0.10)  # higher false alarm in loud env
            else:
                acoustic_conf = self._noisy(0.08, 0.05)

        return {
            "radar": round(self._clip(radar_conf), 4),
            "optical": round(self._clip(optical_conf), 4),
            "acoustic": round(self._clip(acoustic_conf), 4),
            "scenario_name": scenario.name,
            "drone_present": present,
        }


# -------------------------------------------------------------------
# Pre-defined test scenarios
# -------------------------------------------------------------------
def get_test_scenarios():
    return [
        SimulationScenario(
            name="Scenario 1: Clear Day - Drone Present",
            description="Sunny weather, drone flying at mid-range altitude. All sensors working normally.",
            drone_actually_present=True,
            lighting="day",
            weather="clear",
            ambient_noise="quiet",
            radar_blocked=False,
            seed=42,
        ),
        SimulationScenario(
            name="Scenario 2: No Drone - Quiet Environment",
            description="Monitoring area is empty. No UAV activity. Clear conditions.",
            drone_actually_present=False,
            lighting="day",
            weather="clear",
            ambient_noise="quiet",
            radar_blocked=False,
            seed=7,
        ),
        SimulationScenario(
            name="Scenario 3: Night Flight - Drone Present",
            description="Drone detected at night. Optical fails, radar and acoustic carry the decision.",
            drone_actually_present=True,
            lighting="night",
            weather="clear",
            ambient_noise="quiet",
            radar_blocked=False,
            seed=13,
        ),
        SimulationScenario(
            name="Scenario 4: Noisy + Rainy - Uncertain",
            description="Drone present but it's raining and there's loud construction noise nearby. Hard call.",
            drone_actually_present=True,
            lighting="day",
            weather="rain",
            ambient_noise="loud",
            radar_blocked=False,
            seed=99,
        ),
        SimulationScenario(
            name="Scenario 5: Radar Blocked - No Drone",
            description="Radar is terrain-masked, no drone flying. Optical and acoustic both show low confidence.",
            drone_actually_present=False,
            lighting="day",
            weather="clear",
            ambient_noise="quiet",
            radar_blocked=True,
            seed=55,
        ),
        SimulationScenario(
            name="Scenario 6: Foggy Conditions - Drone Present",
            description="Dense fog. Drone present. Optical badly degraded, radar somewhat affected.",
            drone_actually_present=True,
            lighting="day",
            weather="fog",
            ambient_noise="quiet",
            radar_blocked=False,
            seed=21,
        ),
    ]
