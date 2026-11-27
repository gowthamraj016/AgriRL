"""
AgriRL: Adaptive Pest Management via Vision-Inspired Reinforcement Learning
Environment Module: AgGym Agricultural Environment (Sequential Decision-Making)

This module implements a Gym/Gymnasium-compliant agricultural environment with:
1. True sequential decision-making over multi-step growing seasons (25 steps/episode).
2. State-dependent treatment efficacy (biological/chemical efficacy degrades or excels
   based on current pest severity, environmental conditions, and crop vitality).
3. Integer treatment costs (0: None, 1: Low, 2: Medium, 3: High).
4. Principled multi-objective agricultural reward balancing pest reduction, crop health,
   treatment cost, excessive-spraying penalties, and severe-untreated-pest penalties.
5. Strict separation between training and evaluation dataset splits.

NOTE: All treatment outcomes represent simulated agro-ecological responses only.
The RL system acts purely as a decision-support advisory mechanism.
"""

import os
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional


class AgGymEnv(gym.Env):
    """
    State-Dependent Sequential Agricultural Environment for Adaptive Pest Management.

    Observation Space: Continuous Box(9,) bounded in [0.0, 1.0]:
        [0] Pest Damage Severity  (normalized: pest_damage / 100.0)
        [1] Crop Health Score     (normalized: crop_health / 100.0)
        [2] Crop Stress Indicator (normalized: crop_stress / 100.0)
        [3] Temperature           (normalized: temperature / 50.0)
        [4] Humidity              (normalized: humidity / 100.0)
        [5] Soil Moisture         (normalized: soil_moisture / 100.0)
        [6] NDVI                  (clipped: [0.0, 1.0])
        [7] Crop Growth Stage     (normalized: (stage - 1) / 3.0)
        [8] Pest Hotspots         (binary: 0.0 or 1.0)

    Action Space: Discrete(4):
        0: No Treatment     (Cost: 0, Efficacy: 0%)
        1: Low Treatment    (Cost: 1, Biological/spot treatment, state-dependent efficacy ~15-38%)
        2: Medium Treatment (Cost: 2, Standard targeted chemical, state-dependent efficacy ~55-75%)
        3: High Treatment   (Cost: 3, Intensive broad-spectrum chemical, state-dependent efficacy ~80-94%)
    """

    metadata = {"render_modes": ["human"], "render_fps": 10}

    ACTION_NAMES = {
        0: "No Treatment",
        1: "Low Treatment",
        2: "Medium Treatment",
        3: "High Treatment"
    }

    # Integer treatment costs as explicitly specified: No=0, Low=1, Medium=2, High=3
    TREATMENT_COST = {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0}

    def __init__(
        self,
        dataset_path: Optional[str] = None,
        max_episode_steps: int = 25,
        mode: str = "train",
        eval_split_ratio: float = 0.20,
        render_mode: Optional[str] = None,
        seed: Optional[int] = 42
    ):
        super().__init__()

        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode
        self.mode = mode.lower()
        self.current_step = 0

        # Define 4 discrete treatment intensity actions
        self.action_space = spaces.Discrete(4)

        # Define 9-dimensional normalized continuous observation space [0.0, 1.0]
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(9,),
            dtype=np.float32
        )

        # Locate and load the agricultural dataset
        self.dataset_path = self._resolve_dataset_path(dataset_path)
        self.full_dataset = self._load_and_preprocess_dataset(self.dataset_path)

        # Partition into train and unseen evaluation splits
        split_idx = int(len(self.full_dataset) * (1.0 - eval_split_ratio))
        if self.mode == "eval":
            self.dataset = self.full_dataset.iloc[split_idx:].reset_index(drop=True)
        else:
            self.dataset = self.full_dataset.iloc[:split_idx].reset_index(drop=True)

        # Internal unnormalized agricultural state dictionary
        self.state: Dict[str, float] = {}

        self._seed(seed)

    def _resolve_dataset_path(self, path: Optional[str]) -> str:
        """Locates agriculture_dataset.csv across candidate workspace paths."""
        candidates = [
            path,
            "agriculture_dataset.csv",
            os.path.join("AgriRL", "agriculture_dataset.csv"),
            os.path.join("..", "agriculture_dataset.csv"),
            os.path.join(os.path.dirname(__file__), "agriculture_dataset.csv"),
        ]
        for candidate in candidates:
            if candidate and os.path.exists(candidate):
                return candidate
        raise FileNotFoundError("Could not locate 'agriculture_dataset.csv'. Ensure it exists in workspace.")

    def _load_and_preprocess_dataset(self, csv_path: str) -> pd.DataFrame:
        """
        Loads actual features from agriculture_dataset.csv without inventing columns.
        """
        cols_to_read = [
            "Pest_Damage",
            "Crop_Stress_Indicator",
            "Crop_Health_Label",
            "Temperature",
            "Humidity",
            "Soil_Moisture",
            "NDVI",
            "Crop_Growth_Stage",
            "Pest_Hotspots",
            "Rainfall"
        ]
        df = pd.read_csv(csv_path, usecols=cols_to_read)

        # Derive Crop_Health from Crop_Stress_Indicator
        df["Crop_Stress"] = df["Crop_Stress_Indicator"].clip(0.0, 100.0)
        df["Crop_Health"] = (100.0 - df["Crop_Stress"]).clip(0.0, 100.0)

        # Ensure realistic boundaries
        df["Pest_Damage"] = df["Pest_Damage"].clip(0.0, 100.0)
        df["Temperature"] = df["Temperature"].clip(0.0, 50.0)
        df["Humidity"] = df["Humidity"].clip(10.0, 100.0)
        df["Soil_Moisture"] = df["Soil_Moisture"].clip(0.0, 100.0)
        df["NDVI"] = df["NDVI"].clip(0.0, 1.0)
        df["Crop_Growth_Stage"] = df["Crop_Growth_Stage"].clip(1, 4)
        df["Pest_Hotspots"] = df["Pest_Hotspots"].clip(0, 1)

        return df

    def _seed(self, seed: Optional[int] = None):
        if seed is not None:
            np.random.seed(seed)

    def _get_obs(self) -> np.ndarray:
        """Encodes internal state into normalized continuous vector [0.0, 1.0]."""
        obs = np.array([
            self.state["pest_damage"] / 100.0,
            self.state["crop_health"] / 100.0,
            self.state["crop_stress"] / 100.0,
            self.state["temperature"] / 50.0,
            self.state["humidity"] / 100.0,
            self.state["soil_moisture"] / 100.0,
            np.clip(self.state["ndvi"], 0.0, 1.0),
            (self.state["crop_growth_stage"] - 1.0) / 3.0,
            float(self.state["pest_hotspots"])
        ], dtype=np.float32)

        return np.clip(obs, 0.0, 1.0)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resets the environment for a new sequential agricultural episode."""
        super().reset(seed=seed)
        if seed is not None:
            self._seed(seed)

        self.current_step = 0

        if options and "initial_state" in options:
            custom = options["initial_state"]
            pest = float(custom.get("pest_damage", custom.get("Pest Damage", 40.0)))
            stress = float(custom.get("crop_stress", custom.get("Crop Stress", 30.0)))
            health = float(custom.get("crop_health", custom.get("Crop Health", 100.0 - stress)))
            self.state = {
                "pest_damage": pest,
                "crop_health": health,
                "crop_stress": stress,
                "temperature": float(custom.get("temperature", custom.get("Temperature", 25.0))),
                "humidity": float(custom.get("humidity", custom.get("Humidity", 60.0))),
                "soil_moisture": float(custom.get("soil_moisture", custom.get("Soil Moisture", 20.0))),
                "ndvi": float(custom.get("ndvi", custom.get("NDVI", 0.55))),
                "crop_growth_stage": float(custom.get("crop_growth_stage", custom.get("Crop Growth Stage", 2))),
                "pest_hotspots": float(custom.get("pest_hotspots", custom.get("Pest Hotspots", 0))),
            }
        else:
            idx = np.random.randint(0, len(self.dataset))
            row = self.dataset.iloc[idx]
            self.state = {
                "pest_damage": float(row["Pest_Damage"]),
                "crop_health": float(row["Crop_Health"]),
                "crop_stress": float(row["Crop_Stress"]),
                "temperature": float(row["Temperature"]),
                "humidity": float(row["Humidity"]),
                "soil_moisture": float(row["Soil_Moisture"]),
                "ndvi": float(row["NDVI"]),
                "crop_growth_stage": float(row["Crop_Growth_Stage"]),
                "pest_hotspots": float(row["Pest_Hotspots"]),
            }

        obs = self._get_obs()
        info = {
            "step": self.current_step,
            "pest_damage": self.state["pest_damage"],
            "crop_health": self.state["crop_health"],
            "state_dict": self.state.copy()
        }
        return obs, info

    def _compute_state_dependent_efficacy(self, action: int) -> float:
        """
        Calculates treatment efficacy dynamically based on the current agricultural state.
        
        Agronomic Principles:
        - Action 0: 0% efficacy.
        - Action 1 (Low Treatment): Biological/spot spray is effective on mild infestations (~35-38%),
          but biological agents get overwhelmed during severe infestations (drops to ~12-15%).
        - Action 2 (Medium Treatment): Solid standard chemical control (~60-72%).
        - Action 3 (High Treatment): Aggressive knockdown (~85-93%) even under heavy pressure.
        """
        if action == 0:
            return 0.0

        pest = self.state["pest_damage"]
        health = self.state["crop_health"]
        temp = self.state["temperature"]
        hum = self.state["humidity"]

        if action == 1:
            # Low treatment effectiveness drops as pest severity increases
            # (biological agents cannot outpace severe reproduction)
            pest_factor = max(0.25, 1.0 - 0.70 * (pest / 100.0))
            # Healthier crops support natural biocontrol predators better
            health_factor = 0.85 + 0.30 * (health / 100.0)
            efficacy = 0.38 * pest_factor * health_factor
            return float(np.clip(efficacy, 0.10, 0.42))

        elif action == 2:
            # Medium treatment: reliable targeted synthetic intervention
            # Slight efficacy decline under very high pest pressure
            pest_factor = max(0.70, 1.0 - 0.25 * (pest / 100.0))
            # Slightly reduced if rain/humidity washes spray
            weather_factor = 0.92 if hum > 75.0 else 1.0
            efficacy = 0.70 * pest_factor * weather_factor
            return float(np.clip(efficacy, 0.50, 0.75))

        elif action == 3:
            # High treatment: maximum broad-spectrum chemical power
            # Maintains high potency even under severe outbreaks
            weather_factor = 0.95 if hum > 80.0 else 1.0
            efficacy = 0.92 * weather_factor
            return float(np.clip(efficacy, 0.80, 0.95))

        return 0.0

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Executes one sequential decision step in AgGym.
        
        Simulates:
        1. State-dependent treatment efficacy.
        2. Weather-driven pest reproduction and resurgence.
        3. Crop health response (recovery vs pest injury vs chemical phytotoxicity).
        4. Multi-objective reward balancing pest control, health, costs, and penalties.
        """
        assert self.action_space.contains(action), f"Invalid action {action}"

        pest_damage_prev = self.state["pest_damage"]
        crop_health_prev = self.state["crop_health"]
        temp = self.state["temperature"]
        humidity = self.state["humidity"]
        soil_moisture = self.state["soil_moisture"]
        stage = self.state["crop_growth_stage"]
        hotspot = self.state["pest_hotspots"]

        # --- 1. Compute State-Dependent Efficacy ---
        efficacy = self._compute_state_dependent_efficacy(action)

        # --- 2. Simulated Pest Dynamics ---
        # Weather & hotspot growth rate:
        # Pests reproduce fastest in warm (22-35°C) and humid (>60%) environments
        temp_mult = 1.30 if 22.0 <= temp <= 35.0 else 0.75
        hum_mult = 1.25 if humidity >= 60.0 else 0.80
        hotspot_mult = 1.40 if hotspot == 1 else 1.0
        base_growth = 4.5 * temp_mult * hum_mult * hotspot_mult

        # Residual growth is suppressed more by high-intensity treatments
        pest_suppressed = pest_damage_prev * (1.0 - efficacy)
        pest_resurgence = base_growth * max(0.15, 1.0 - 0.75 * efficacy)
        pest_damage_next = float(np.clip(pest_suppressed + pest_resurgence, 0.0, 100.0))

        # --- 3. Simulated Crop Health Dynamics ---
        # High pest severity inflicts significant tissue and yield loss
        pest_injury = (pest_damage_next / 100.0) * 7.5

        # Crops exhibit natural vegetative recovery when pest burden is low
        natural_recovery = max(0.0, 1.0 - (pest_damage_next / 100.0)) * 3.0

        # Phytotoxicity / chemical stress from excessive or premature spraying:
        # High treatment on healthy / low-pest crops causes leaf burn and soil burden
        phytotoxicity = 0.0
        if action == 3:
            if pest_damage_prev < 25.0:
                phytotoxicity = 5.0  # Severe scorch on healthy crop
            elif pest_damage_prev < 40.0:
                phytotoxicity = 2.5
        elif action == 2:
            if pest_damage_prev < 15.0:
                phytotoxicity = 2.0  # Mild chemical drag

        crop_health_next = float(np.clip(
            crop_health_prev + natural_recovery - pest_injury - phytotoxicity,
            0.0,
            100.0
        ))
        crop_stress_next = 100.0 - crop_health_next

        # --- 4. Environmental and Growth Progression ---
        # Advance phenological stage across the season
        if self.current_step > 0 and self.current_step % 7 == 0:
            self.state["crop_growth_stage"] = min(4.0, stage + 1.0)

        # Realistic stochastic environmental drift
        self.state["temperature"] = float(np.clip(temp + np.random.uniform(-1.2, 1.2), 5.0, 48.0))
        self.state["humidity"] = float(np.clip(humidity + np.random.uniform(-2.5, 2.5), 15.0, 95.0))
        self.state["soil_moisture"] = float(np.clip(soil_moisture + np.random.uniform(-1.5, 1.5), 5.0, 85.0))
        self.state["ndvi"] = float(np.clip(0.12 + 0.76 * (crop_health_next / 100.0) + np.random.uniform(-0.015, 0.015), 0.0, 1.0))
        self.state["pest_damage"] = pest_damage_next
        self.state["crop_health"] = crop_health_next
        self.state["crop_stress"] = crop_stress_next

        # Pest hotspots dissipate under medium/high chemical treatment
        if action >= 2:
            self.state["pest_hotspots"] = 0.0
        elif np.random.rand() < 0.10 and pest_damage_next > 50.0:
            self.state["pest_hotspots"] = 1.0

        # --- 5. Improved Multi-Objective Reward Calculation ---
        # Concept:
        # Reward = pest-control benefit + crop-health benefit - treatment cost
        #          - excessive-treatment penalty - severe-untreated-pest penalty

        # A. Pest-Control Benefit:
        # Rewards active reduction of pest damage, plus sustaining low infestation
        pest_reduction = max(0.0, pest_damage_prev - pest_damage_next) / 100.0
        pest_control_benefit = (4.0 * pest_reduction) + (2.5 * (1.0 - pest_damage_next / 100.0))

        # B. Crop-Health Benefit:
        crop_health_benefit = 2.5 * (crop_health_next / 100.0)

        # C. Treatment Cost: Integer costs [0, 1, 2, 3]
        treatment_cost = self.TREATMENT_COST[action]

        # D. Excessive-Treatment Penalty:
        # Strictly penalizes applying high chemical intensity when pest pressure is below required threshold
        excessive_penalty = 0.0
        if action == 3:
            if pest_damage_prev < 25.0:
                excessive_penalty = 4.00  # Extreme overkill on clean crop
            elif pest_damage_prev < 40.0:
                excessive_penalty = 2.50  # Overkill on low pest
            elif pest_damage_prev < 55.0:
                excessive_penalty = 1.30  # High chemical spray unnecessary for moderate pest
        elif action == 2:
            if pest_damage_prev < 20.0:
                excessive_penalty = 2.50  # Unnecessary chemical intervention
            elif pest_damage_prev < 32.0:
                excessive_penalty = 1.00  # Low treatment preferred for mild pest
        elif action == 1:
            if pest_damage_prev < 18.0:
                excessive_penalty = 0.60  # Restraint preferred for clean field

        # E. Severe-Untreated-Pest Penalty:
        # Severe penalty if pest damage escalates and agent fails to intervene appropriately
        untreated_penalty = 0.0
        if pest_damage_prev > 40.0 and action == 0:
            untreated_penalty = 1.20 + 0.04 * (pest_damage_prev - 40.0)
        if pest_damage_prev > 60.0:
            if action == 0:
                untreated_penalty = 3.20 + 0.05 * (pest_damage_prev - 60.0)
            elif action == 1:
                # Low treatment is biologically inadequate for severe pest crises
                untreated_penalty = 1.80

        total_reward = float(
            pest_control_benefit
            + crop_health_benefit
            - treatment_cost
            - excessive_penalty
            - untreated_penalty
        )

        # --- 6. Sequential Termination & Truncation ---
        self.current_step += 1
        terminated = bool(crop_health_next <= 5.0)  # Crop collapse
        truncated = bool(self.current_step >= self.max_episode_steps)

        obs = self._get_obs()
        info = {
            "step": self.current_step,
            "action": action,
            "action_name": self.ACTION_NAMES[action],
            "efficacy": efficacy,
            "pest_damage_prev": pest_damage_prev,
            "pest_damage_next": pest_damage_next,
            "crop_health_prev": crop_health_prev,
            "crop_health_next": crop_health_next,
            "pest_control_benefit": pest_control_benefit,
            "crop_health_benefit": crop_health_benefit,
            "treatment_cost": treatment_cost,
            "excessive_penalty": excessive_penalty,
            "untreated_penalty": untreated_penalty,
            "reward": total_reward,
            "state": self.state.copy()
        }

        return obs, total_reward, terminated, truncated, info

    def render(self):
        """Prints readable field status."""
        print(f"[AgGym Step {self.current_step:02d}] "
              f"Pest: {self.state['pest_damage']:.1f}% | "
              f"Health: {self.state['crop_health']:.1f}% | "
              f"Temp: {self.state['temperature']:.1f}°C | "
              f"Hum: {self.state['humidity']:.1f}% | "
              f"Moisture: {self.state['soil_moisture']:.1f}% | "
              f"NDVI: {self.state['ndvi']:.2f}")


# Re-register updated AgGym-v0 environment
gym.register(
    id="AgGym-v0",
    entry_point="agrirl_env:AgGymEnv",
    max_episode_steps=25,
)
