"""Optionally train seed-specific models with unchanged Phase 1 trainers."""

import importlib.util
from pathlib import Path
from types import ModuleType

from phase2_enhanced.config import OUTPUT_ROOT, PROJECT_ROOT, SAMPLE_EFFICIENCY_BUDGET
from phase2_enhanced.evaluation.training_instrumentation import (
    add_training_artifact_summary,
    instrumented_training_classes,
)

TRAINER_PATHS = {
    "PPO": PROJECT_ROOT / "train_ppo.py",
    "TRPO": PROJECT_ROOT / "trpo_experiment" / "train_trpo.py",
    "DDQN": PROJECT_ROOT / "ddqn_experiment" / "train_ddqn.py",
    "A2C": PROJECT_ROOT / "a2c_experiment" / "train_a2c.py",
}


def _import_trainer(algorithm: str) -> ModuleType:
    path = TRAINER_PATHS[algorithm]
    spec = importlib.util.spec_from_file_location(f"agrirl_phase2_{algorithm.lower()}_trainer", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to import the existing {algorithm} trainer at {path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def train_seed_models(
    algorithms: list[str],
    seeds: tuple[int, ...],
    total_timesteps: int | None = None,
) -> dict[str, dict[int, Path]]:
    """Train instrumented seed runs under Phase 2 outputs only."""
    models: dict[str, dict[int, Path]] = {}
    for algorithm in algorithms:
        name = algorithm.upper()
        if name not in TRAINER_PATHS:
            raise ValueError(f"No Phase 1 training script is registered for {algorithm!r}.")
        trainer = _import_trainer(name)
        models[name] = {}
        for seed in seeds:
            directory = OUTPUT_ROOT / "multi_seed" / f"training_seed_{seed}" / name.lower()
            model_path = directory / "models" / f"agrirl_{name.lower()}_seed_{seed}.zip"
            log_path = directory / "logs" / "training_log.csv"
            summary_path = directory / "results" / "training_summary.json"
            diagnostics_dir = directory / "diagnostics"
            diagnostics_path = diagnostics_dir / "training_diagnostics.csv"
            memory_path = diagnostics_dir / "process_memory.csv"
            checkpoint_evaluations_path = diagnostics_dir / "checkpoint_evaluations.csv"
            if any(path.exists() for path in (model_path, log_path, summary_path)):
                raise FileExistsError(
                    f"Refusing to overwrite an existing seed run: {directory}. "
                    "Move it aside or choose a new output directory."
                )
            kwargs = {"seed": seed}
            kwargs["total_timesteps"] = (
                total_timesteps if total_timesteps is not None else SAMPLE_EFFICIENCY_BUDGET
            )
            _, _, captured = instrumented_training_classes(
                trainer,
                name,
                diagnostics_path,
                memory_path,
                checkpoint_evaluations_path,
            )
            try:
                if name == "PPO":
                    trainer.train(
                        **kwargs, model_save_path=str(model_path),
                        log_csv_path=str(log_path), summary_json_path=str(summary_path),
                    )
                else:
                    trainer.train(
                        **kwargs, model_path=model_path, log_path=log_path,
                        summary_path=summary_path,
                    )
            finally:
                captured["persist"]()
                algorithm_attribute = {"PPO": "PPO", "TRPO": "TRPO", "DDQN": "DoubleDQN"}[name]
                setattr(trainer, algorithm_attribute, captured["original_model_class"])
                trainer.TrainingLoggerCallback = captured["original_callback_class"]
            if not model_path.is_file():
                raise RuntimeError(f"{name} trainer returned without creating {model_path}.")
            add_training_artifact_summary(
                summary_path,
                captured,
                diagnostics_path=diagnostics_path,
                memory_profile_path=memory_path,
                checkpoint_evaluations_path=checkpoint_evaluations_path,
            )
            models[name][seed] = model_path
    return models
