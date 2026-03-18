# simple weighted fusion for drone sensors
# weights: radar 0.40, optical 0.35, acoustic 0.25
#
# Author: Muhammad Awais

from dataclasses import dataclass, field


@dataclass
class SensorInput:
    # 0.0 = no drone, 1.0 = yes drone, None = offline
    radar = None
    optical = None
    acoustic = None

    def validate(self):
        for name, val in [("radar", self.radar), ("optical", self.optical), ("acoustic", self.acoustic)]:
            if val is not None and not (0.0 <= val <= 1.0):
                raise ValueError(f"Sensor '{name}' confidence must be in [0, 1], got {val}")


@dataclass
class FusionResult:
    radar_conf = None
    optical_conf = None
    acoustic_conf = None
    fused_score = 0.0
    decision = ""           # "Drone Present" | "No Drone" | "Uncertain"
    confidence_level = ""   # "High" | "Medium" | "Low"
    active_sensors = 0      # how many sensors contributed to the decision


class DroneDecisionFusion:

    DEFAULT_WEIGHTS = {
        "radar": 0.40,
        "optical": 0.35,
        "acoustic": 0.25,
    }

    def __init__(
        self,
        weights = None,
        present_threshold = 0.60,
        no_drone_threshold = 0.35,
    ):
        self.weights = weights if weights else dict(self.DEFAULT_WEIGHTS)
        self.present_threshold = present_threshold
        self.no_drone_threshold = no_drone_threshold

        # quick sanity check
        total = sum(self.weights.values())
        if not (0.99 <= total <= 1.01):
            raise ValueError(f"Weights should sum to 1.0, got {total:.3f}")

    def decide(self, sensor_input):
        sensor_input.validate()

        readings = {
            "radar": sensor_input.radar,
            "optical": sensor_input.optical,
            "acoustic": sensor_input.acoustic,
        }

        # filter out None (offline sensors)
        active = {k: v for k, v in readings.items() if v is not None}

        if not active:
            # no sensors at all - can't make any decision
            return FusionResult(
                radar_conf=None, optical_conf=None, acoustic_conf=None,
                fused_score=0.5, decision="Uncertain",
                confidence_level="Low", active_sensors=0
            )

        # redistribute weight proportionally among active sensors
        active_weight_total = sum(self.weights[k] for k in active)
        fused_score = sum(
            (self.weights[k] / active_weight_total) * v
            for k, v in active.items()
        )

        # determine decision
        if fused_score >= self.present_threshold:
            decision = "Drone Present"
        elif fused_score <= self.no_drone_threshold:
            decision = "No Drone"
        else:
            decision = "Uncertain"

        # rough confidence level in the decision itself
        margin_to_boundary = min(
            abs(fused_score - self.present_threshold),
            abs(fused_score - self.no_drone_threshold)
        )
        if margin_to_boundary > 0.15:
            confidence_level = "High"
        elif margin_to_boundary > 0.07:
            confidence_level = "Medium"
        else:
            confidence_level = "Low"

        return FusionResult(
            radar_conf=sensor_input.radar,
            optical_conf=sensor_input.optical,
            acoustic_conf=sensor_input.acoustic,
            fused_score=round(fused_score, 4),
            decision=decision,
            confidence_level=confidence_level,
            active_sensors=len(active),
        )
