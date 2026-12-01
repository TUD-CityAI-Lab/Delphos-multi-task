"""
trainer/trainer.py

: author: Gabriel Nova
: date: Jun 5, 2026
: version: 0.1.0
: purpose: Multi-task Delphos trainer.
"""


from __future__ import annotations

from pathlib import Path
from typing import Optional

import random
import time
import numpy as np
import torch
import json
import pandas as pd
from agent.delphos import Delphos
from agent.replay_buffer import UniformReplayBuffer
from mdp.runtime import build_runtime

from mdp.runtime import Runtime
from mdp.catalogue import Catalogue
from .episode import EpisodeResult, run_episode

from diagnostics.diagnostics_logger import DiagnosticsLogger
from diagnostics.diagnostics_summary import export_all_csvs


def _parallel_worker_generate_episode(
    agent: Delphos,
    runtime: Runtime,
    epsilon: float,
    discount_factor: float,
    horizon_kappa: float,
    seed: Optional[int] = None,
    boltzmann: bool = False,
    temperature: float = 1.0) -> EpisodeResult:
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    return run_episode(agent=agent, runtime=runtime, epsilon=epsilon, discount_factor=discount_factor, horizon_kappa=horizon_kappa, boltzmann=boltzmann, temperature=temperature)


class Trainer:
    def __init__(self, agent: Delphos, runtimes: dict[int, Runtime], catalogue: Catalogue, linear_additive: bool,
                    replay_buffer: UniformReplayBuffer, epsilon_schedule: list[float] = None, 
                    batch_size: int = 64, horizon_kappa: float = 2.0, 
                    checkpoint_dir: Optional[str] = None, seed: Optional[int] = 123, checkpoint_frequency: int = 500,
                    diag_logger_cap: Optional[int] = None, num_workers: int = 1):
        self.agent = agent
        self.runtimes = runtimes
        self.catalogue = catalogue
        self.linear_additive = linear_additive
        self.replay_buffer = replay_buffer
        self.batch_size = int(batch_size)
        self.horizon_kappa = float(horizon_kappa)
        self.epsilon_schedule = self.linear_epsilon_schedule() if epsilon_schedule is None else epsilon_schedule
        self.episode_count = 0
        self.learn_steps = 0
        self.current_epsilon = next(iter(self.epsilon_schedule))
        self.checkpoint_dir = None if checkpoint_dir is None else Path(checkpoint_dir)
        self.checkpoint_frequency = int(checkpoint_frequency)
        self.seed = seed
        self.round_count = 0
        self.num_workers = int(num_workers)
        self._pool = None

        # Automatically scale diagnostics logger cap to store all trajectories (T x D in round mode)
        total_episodes_round_mode = len(self.runtimes) * len(self.epsilon_schedule)
        if diag_logger_cap is not None:
            effective_cap = int(diag_logger_cap) if int(diag_logger_cap) > 0 else None
        else:
            effective_cap = max(100_000, total_episodes_round_mode)
        self.diag_logger = DiagnosticsLogger(cap=effective_cap)

        # Timing tracking
        self.total_training_time_seconds: float = 0.0
        self.nn_training_time_seconds: float = 0.0
        self.mnl_estimation_time_seconds: float = 0.0
        self.nn_rollout_time_seconds: float = 0.0
        self._active_train_start_time: Optional[float] = None

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

    @property
    def current_total_time_seconds(self) -> float:
        t = self.total_training_time_seconds
        if self._active_train_start_time is not None:
            t += time.time() - self._active_train_start_time
        return t

    def timing_summary(self) -> dict:
        total_t = self.current_total_time_seconds
        nn_t = self.nn_training_time_seconds
        mnl_t = self.mnl_estimation_time_seconds
        rollout_t = self.nn_rollout_time_seconds
        other_t = max(0.0, total_t - (nn_t + mnl_t))

        pct_nn = (nn_t / total_t * 100.0) if total_t > 0 else 0.0
        pct_mnl = (mnl_t / total_t * 100.0) if total_t > 0 else 0.0
        pct_rollout = (rollout_t / total_t * 100.0) if total_t > 0 else 0.0

        return {
            "total_training_time_seconds": round(total_t, 4),
            "nn_training_time_seconds": round(nn_t, 4),
            "mnl_estimation_time_seconds": round(mnl_t, 4),
            "nn_rollout_time_seconds": round(rollout_t, 4),
            "other_time_seconds": round(other_t, 4),
            "nn_training_time_pct": round(pct_nn, 2),
            "mnl_estimation_time_pct": round(pct_mnl, 2),
            "nn_rollout_time_pct": round(pct_rollout, 2),
            "episodes": self.episode_count,
            "rounds": self.round_count,
            "learn_steps": self.learn_steps,
            "avg_mnl_time_per_episode": round(mnl_t / max(self.episode_count, 1), 4),
            "avg_nn_time_per_update": round(nn_t / max(self.learn_steps, 1), 4),
        }

    def save_timing_summary(self, target_dir: Optional[Path] = None) -> None:
        save_dir = target_dir if target_dir is not None else self.checkpoint_dir
        if save_dir is None:
            return
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        summary = self.timing_summary()

        json_path = save_dir / "timing_summary.json"
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=4)

        csv_path = save_dir / "timing_summary.csv"
        df = pd.DataFrame([summary])
        df.to_csv(csv_path, index=False)

    def summary(self) -> dict:
        return {
            "trainer": "Trainer",
            "episodes": self.episode_count,
            "learn_steps": self.learn_steps,
            "batch_size": self.batch_size,  
            "horizon_kappa": self.horizon_kappa,
            "num_tasks": len(self.runtimes),
            "num_workers": self.num_workers,
            "checkpoint_dir": (None if self.checkpoint_dir is None else str(self.checkpoint_dir)),
            "timing": self.timing_summary(),
            "agent": self.agent.summary(),
        }

    def generate_episode(self, runtime: Runtime, epsilon: float, boltzmann: bool = False, temperature: float = 1.0) -> EpisodeResult:
        _episode = run_episode(self.agent, runtime, epsilon, self.agent.discount_factor, self.horizon_kappa, boltzmann, temperature)
        return _episode
    
    def generate_episode_topk(self,runtime: Runtime,k: int = 5,temperature: float | None = None,) -> EpisodeResult:
        return run_episode(self.agent, runtime, temperature, self.agent.discount_factor, self.horizon_kappa, top_k=k, )

    def store_episode(self, episode: EpisodeResult) -> None:
        self.replay_buffer.add_episode(episode.transitions)

    def update_from_replay(self) -> Optional[dict]:
        sampled = self.replay_buffer.sample(self.batch_size)
        if sampled is None:
            return None
        batch, indices, is_w = sampled
        t_start = time.time()
        result = self.agent.update_from_batch(batch, indices, is_w, self.runtimes, self.replay_buffer)
        update_time = time.time() - t_start
        self.nn_training_time_seconds += update_time

        if result is not None:
            self.diag_logger.log_update(
                episode=self.episode_count,
                round_idx=self.round_count,
                epsilon=self.current_epsilon,
                loss=result["loss"],
                td_errors=result["td_errors"],
                q_values_sa=result["q_values_sa"],
                target_values=result["target_values"],
                grad_norm=result["grad_norm"],
                param_update_magnitude=result["param_update_magnitude"],
                update_time_seconds=update_time,
            )

        self.learn_steps += 1
        return result

    def _init_pool(self) -> None:
        if self.num_workers > 1 and self._pool is None:
            import torch.multiprocessing as mp
            try:
                mp.set_start_method("spawn", force=False)
            except RuntimeError:
                pass
            self.agent.share_memory()
            self._pool = mp.Pool(processes=self.num_workers)

    def _get_worker_pool(self):
        if self._pool is None:
            self._init_pool()
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            try:
                self._pool.terminate()
                self._pool.join()
            except Exception:
                pass
            self._pool = None

    def __del__(self) -> None:
        self.close()

    def run_round(self, epsilon: float) -> dict:
        rewards = []
        tasks = list(self.runtimes.values())
        random.shuffle(tasks)

        if self.num_workers > 1 and len(tasks) > 1:
            pool = self._get_worker_pool()
            worker_args = [
                (
                    self.agent,
                    runtime,
                    epsilon,
                    self.agent.discount_factor,
                    self.horizon_kappa,
                    (self.seed + self.episode_count + i) if self.seed is not None else None,
                )
                for i, runtime in enumerate(tasks)
            ]
            episodes = pool.starmap(_parallel_worker_generate_episode, worker_args)
        else:
            episodes = [self.generate_episode(runtime, epsilon) for runtime in tasks]

        for episode in episodes:
            self.mnl_estimation_time_seconds += getattr(episode, "mnl_time_seconds", 0.0)
            self.nn_rollout_time_seconds += getattr(episode, "nn_rollout_seconds", 0.0)
            if self.diag_logger is not None:
                self.diag_logger.log_episode(
                    task_id=episode.task_id,
                    task_name=episode.task_name,
                    episode=self.episode_count,
                    round_idx=self.round_count,
                    epsilon=epsilon,
                    reward=episode.reward,
                    L_e=episode.episode_length,
                    H_tau=episode.horizon,
                    forced_stop=episode.forced_stop,
                    spec_key=episode.specification_key,
                    action_sequence=episode.action_indices,
                    valid_actions_per_step=episode.valid_actions_per_step,
                    unique_specifications=episode.unique_specifications,
                    unique_actions=episode.unique_actions,
                    runtime_seconds=episode.runtime_seconds,
                    z_states=episode.z_states,
                    mnl_time_seconds=getattr(episode, "mnl_time_seconds", 0.0),
                    nn_rollout_seconds=getattr(episode, "nn_rollout_seconds", 0.0),
                )
            self.store_episode(episode)
            rewards.append(episode.reward)
            self.episode_count += 1
        update_result = self.update_from_replay()
        self.round_count += 1
        self.maybe_save_checkpoint()
        return {"mean_reward": float(np.mean(rewards)), "update": update_result}

    def run_episode(self, epsilon: float) -> dict:
        runtime = random.choice(list(self.runtimes.values()))
        episode = self.generate_episode(runtime, epsilon)
        self.mnl_estimation_time_seconds += getattr(episode, "mnl_time_seconds", 0.0)
        self.nn_rollout_time_seconds += getattr(episode, "nn_rollout_seconds", 0.0)
        if self.diag_logger is not None:
            self.diag_logger.log_episode(
                task_id=episode.task_id,
                task_name=episode.task_name,
                episode=self.episode_count,
                round_idx=self.round_count,
                epsilon=epsilon,
                reward=episode.reward,
                L_e=episode.episode_length,
                H_tau=episode.horizon,
                forced_stop=episode.forced_stop,
                spec_key=episode.specification_key,
                action_sequence=episode.action_indices,
                valid_actions_per_step=episode.valid_actions_per_step,
                unique_specifications=episode.unique_specifications,
                unique_actions=episode.unique_actions,
                runtime_seconds=episode.runtime_seconds,
                z_states=episode.z_states,
                mnl_time_seconds=getattr(episode, "mnl_time_seconds", 0.0),
                nn_rollout_seconds=getattr(episode, "nn_rollout_seconds", 0.0),
            )

        self.store_episode(episode)
        self.episode_count += 1
        update_result = self.update_from_replay()
        self.round_count += 1
        self.maybe_save_checkpoint()
        return {"mean_reward": float(episode.reward), "update": update_result}

    def get_runtime(self, task_id: int) -> Runtime:
        return self.runtimes[int(task_id)]

    def train_rounds(self, n_rounds: int, epsilon: float) -> None:
        self._init_pool()
        try:
            for _ in range(int(n_rounds)):
                self.run_round(epsilon=epsilon)
        finally:
            self.close()
            
    def train(self) -> None:        
        self.agent.full_training_mode()
        self._active_train_start_time = time.time()
        self._init_pool()
        
        try:
            remaining_schedule = self.epsilon_schedule[self.round_count:]
            if self.round_count > 0:
                print(f"Resuming training loop at round {self.round_count}/{len(self.epsilon_schedule)} (epsilon={remaining_schedule[0] if remaining_schedule else self.current_epsilon:.4f})")
            for epsilon in remaining_schedule:
                self.current_epsilon = float(epsilon)
                self.run_round(self.current_epsilon)
        finally:
            self.close()
            if self._active_train_start_time is not None:
                self.total_training_time_seconds += time.time() - self._active_train_start_time
                self._active_train_start_time = None

        timing = self.timing_summary()
        print(f"\n{'='*60}")
        print(f"Training Finished | Timing Summary")
        print(f"{'-'*60}")
        print(f"Total Training Time:        {timing['total_training_time_seconds']:>8.2f}s (100.0%)")
        print(f"MNL Estimation Time:        {timing['mnl_estimation_time_seconds']:>8.2f}s ({timing['mnl_estimation_time_pct']:>5.1f}%)")
        print(f"Neural Network Train Time:  {timing['nn_training_time_seconds']:>8.2f}s ({timing['nn_training_time_pct']:>5.1f}%)")
        print(f"NN Rollout/Inference Time:  {timing['nn_rollout_time_seconds']:>8.2f}s ({timing['nn_rollout_time_pct']:>5.1f}%)")
        print(f"Other Overhead:             {timing['other_time_seconds']:>8.2f}s")
        print(f"{'-'*60}")
        print(f"Rounds: {self.round_count} | Episodes: {self.episode_count} | Updates: {self.learn_steps}")
        print(f"Avg MNL Time / Episode:     {timing['avg_mnl_time_per_episode']:>8.4f}s")
        print(f"Avg NN Time / Update:       {timing['avg_nn_time_per_update']:>8.4f}s")
        print(f"{'='*60}\n")

        if self.checkpoint_dir is not None:
            self.save_timing_summary()
            checkpoint_path = self.checkpoint_dir / "latest_checkpoint.pt"
            summary_path = self.checkpoint_dir / "latest_summary.json"
            self.save_checkpoint(path=checkpoint_path, save_mode="full")
            with open(summary_path, "w") as f:
                json.dump(self.checkpoint_summary(), f, indent=4)
            export_all_csvs(logger=self.diag_logger, run_dir=self.checkpoint_dir)

    def train_episode(self) -> None:        
        """Episode-based Multi-Task Training (train_II / Episode Mode).
        
        In each step across self.epsilon_schedule (length T), a single task is sampled at random,
        1 episode is executed (1 Apollo model estimation), stored in replay, and 1 gradient update
        is performed. Across T steps, exactly T Apollo models are estimated in total (~T/D per task).
        """
        self.agent.full_training_mode()
        self._active_train_start_time = time.time()
        
        try:
            remaining_schedule = self.epsilon_schedule[self.round_count:]
            if self.round_count > 0:
                print(f"Resuming episode training loop at step {self.round_count}/{len(self.epsilon_schedule)} (epsilon={remaining_schedule[0] if remaining_schedule else self.current_epsilon:.4f})")
            for epsilon in remaining_schedule:
                self.current_epsilon = float(epsilon)
                self.run_episode(self.current_epsilon)
        finally:
            if self._active_train_start_time is not None:
                self.total_training_time_seconds += time.time() - self._active_train_start_time
                self._active_train_start_time = None

        timing = self.timing_summary()
        print(f"\n{'='*60}")
        print(f"Training Finished (train_II / Episode Mode) | Timing Summary")
        print(f"{'-'*60}")
        print(f"Total Training Time:        {timing['total_training_time_seconds']:>8.2f}s (100.0%)")
        print(f"MNL Estimation Time:        {timing['mnl_estimation_time_seconds']:>8.2f}s ({timing['mnl_estimation_time_pct']:>5.1f}%)")
        print(f"Neural Network Train Time:  {timing['nn_training_time_seconds']:>8.2f}s ({timing['nn_training_time_pct']:>5.1f}%)")
        print(f"NN Rollout/Inference Time:  {timing['nn_rollout_time_seconds']:>8.2f}s ({timing['nn_rollout_time_pct']:>5.1f}%)")
        print(f"Other Overhead:             {timing['other_time_seconds']:>8.2f}s")
        print(f"{'-'*60}")
        print(f"Steps: {self.round_count} | Episodes: {self.episode_count} | Updates: {self.learn_steps}")
        print(f"Avg MNL Time / Episode:     {timing['avg_mnl_time_per_episode']:>8.4f}s")
        print(f"Avg NN Time / Update:       {timing['avg_nn_time_per_update']:>8.4f}s")
        print(f"{'='*60}\n")

        if self.checkpoint_dir is not None:
            self.save_timing_summary()
            checkpoint_path = self.checkpoint_dir / "latest_checkpoint.pt"
            summary_path = self.checkpoint_dir / "latest_summary.json"
            self.save_checkpoint(path=checkpoint_path, save_mode="full")
            with open(summary_path, "w") as f:
                json.dump(self.checkpoint_summary(), f, indent=4)
            export_all_csvs(logger=self.diag_logger, run_dir=self.checkpoint_dir)

    def add_task(self, task, overwrite: bool = False) -> Runtime:      
        task_id = int(task.id)
        if task_id in self.runtimes and not overwrite:
            raise ValueError(f"Task id {task_id} already exists. Use overwrite=True to replace it.")

        runtime = build_runtime(task=task, catalogue=self.catalogue, linear_additive=self.linear_additive, device=str(self.agent.device))
        self.runtimes[task_id] = runtime   
        return runtime

    # =====================================================
    # Checkpointing
    # =====================================================
    def save_checkpoint(self, path: str | Path, save_mode: str = "full", extra_metadata: Optional[dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "trainer": {
                "round_count": self.round_count,
                "episode_count": self.episode_count,
                "learn_steps": self.learn_steps,
                "current_epsilon": self.current_epsilon,
                "batch_size": self.batch_size,
                "horizon_kappa": self.horizon_kappa,
                "epsilon_schedule": self.epsilon_schedule,
                "linear_additive": self.linear_additive,
                "seed": self.seed,
                "total_training_time_seconds": self.total_training_time_seconds,
                "nn_training_time_seconds": self.nn_training_time_seconds,
                "mnl_estimation_time_seconds": self.mnl_estimation_time_seconds,
                "nn_rollout_time_seconds": self.nn_rollout_time_seconds,
            },
            "timing": self.timing_summary(),
            "trainer_summary": self.summary(),
            "rng": {"numpy": np.random.get_state(), "torch": torch.get_rng_state(), "python": random.getstate()},
        }
        agent_path = str(path) + ".agent.tmp"
        self.agent.save_checkpoint(agent_path, save_mode, extra_metadata)
        checkpoint["agent_checkpoint"] = torch.load(agent_path, map_location="cpu", weights_only=False)
        Path(agent_path).unlink(missing_ok=True)
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str | Path, load_mode: str = "resume") -> dict:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        checkpoint = torch.load(path, map_location=self.agent.device, weights_only=False)

        if "trainer" not in checkpoint:
            raise ValueError("Checkpoint does not contain trainer state.")
        if "agent_checkpoint" not in checkpoint:
            raise ValueError("Checkpoint does not contain agent state.")

        rng_state = checkpoint.get("rng")
        if rng_state is not None:
            np.random.set_state(rng_state["numpy"])
            torch.set_rng_state(rng_state["torch"])
            random.setstate(rng_state["python"])

        trainer_state = checkpoint["trainer"]
        self.round_count = int(trainer_state.get("round_count", 0))
        self.episode_count = int(trainer_state.get("episode_count", 0))
        self.learn_steps = int(trainer_state.get("learn_steps", 0))
        self.current_epsilon = float(trainer_state.get("current_epsilon", self.current_epsilon))
        self.total_training_time_seconds = float(trainer_state.get("total_training_time_seconds", 0.0))
        self.nn_training_time_seconds = float(trainer_state.get("nn_training_time_seconds", 0.0))
        self.mnl_estimation_time_seconds = float(trainer_state.get("mnl_estimation_time_seconds", 0.0))
        self.nn_rollout_time_seconds = float(trainer_state.get("nn_rollout_time_seconds", 0.0))
        agent_ckpt = checkpoint.get("agent_checkpoint")
        if isinstance(agent_ckpt, dict):
            agent_metadata = self.agent.load_checkpoint(agent_ckpt, load_mode=load_mode)
        else:
            tmp_agent_path = Path(f"/tmp/agent_{os.getpid()}_{id(checkpoint)}.tmp")
            try:
                torch.save(agent_ckpt, tmp_agent_path)
                agent_metadata = self.agent.load_checkpoint(str(tmp_agent_path), load_mode=load_mode)
            finally:
                tmp_agent_path.unlink(missing_ok=True)

        # Restore diagnostics history from checkpoint dir if available
        ckpt_dir = path.parent
        if self.diag_logger is not None:
            self.diag_logger.load_from_dir(ckpt_dir)

        return {
            "trainer": trainer_state,
            "agent": agent_metadata,
            "timing": checkpoint.get("timing", {}),
            "trainer_summary": checkpoint.get("trainer_summary", {})
        }

    def checkpoint_summary(self) -> dict:
        summary = {
            "trainer": self.summary(),
            "timing": self.timing_summary(),
            "agent": self.agent.summary(),
            "tasks": {
                task_id: {
                    "id": runtime.task.id,
                    "name": runtime.task.name,
                    "yaml_path": str(runtime.task.yaml_path),
                    "dataset_path": str(runtime.task.dataset_path),
                    "rewards_path": str(runtime.task.rewards_path)
                } for task_id, runtime in self.runtimes.items()
            }
        }
        return summary

    def maybe_save_checkpoint(self) -> None:
        if self.checkpoint_dir is None:
            return
        if self.episode_count == 0:
            return
        if self.round_count % self.checkpoint_frequency != 0:
            return

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = self.checkpoint_dir / "latest_checkpoint.pt"
        summary_path = self.checkpoint_dir / "latest_summary.json"

        self.save_checkpoint(path=checkpoint_path, save_mode="full")

        with open(summary_path, "w") as f:
            json.dump(self.checkpoint_summary(), f, indent=4)

        self.save_timing_summary()

        if self.diag_logger is not None:
            export_all_csvs(logger=self.diag_logger, run_dir=self.checkpoint_dir)

        print(f"Checkpoint saved (round={self.round_count}, episodes={self.episode_count}, updates={self.learn_steps}) -> {checkpoint_path}")

    @staticmethod
    def linear_epsilon_schedule(epsilon_start: float = 1.0, epsilon_end: float = 0.05, n_rounds: int = 10_000) -> list[float]:
        return np.linspace(epsilon_start, epsilon_end, n_rounds).tolist()

    @staticmethod
    def is_training_finished(checkpoint_dir: str | Path, required_learn_steps: int = 10_000) -> tuple[bool, int]:
        """
        Check whether training in checkpoint_dir has completed.

        Training is considered completed if:
          1. The final diagnostics summary (diversity_summary.json) exists, OR
          2. The recorded rounds >= required_learn_steps, OR
          3. The recorded learn_steps >= required_learn_steps.

        Args:
            checkpoint_dir: Directory where checkpoints and summaries are stored.
            required_learn_steps: Target number of learn steps/rounds to consider training completed (default 10,000).

        Returns:
            (is_finished, current_learn_steps):
                - is_finished: True if completed, False otherwise.
                - current_learn_steps: Number of learn steps recorded (0 if missing).
        """
        checkpoint_dir = Path(checkpoint_dir)
        summary_path = checkpoint_dir / "latest_summary.json"
        diversity_path = checkpoint_dir / "diversity_summary.json"

        steps = 0
        rounds = 0

        if summary_path.exists():
            try:
                with open(summary_path, "r") as f:
                    data = json.load(f)
                trainer_data = data.get("trainer", {})
                timing_data = data.get("timing", {})
                steps = int(trainer_data.get("learn_steps", timing_data.get("learn_steps", 0)))
                rounds = int(timing_data.get("rounds", 0))
            except Exception:
                pass
        elif (checkpoint_dir / "latest_checkpoint.pt").exists():
            try:
                ckpt = torch.load(checkpoint_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
                t_state = ckpt.get("trainer", {})
                steps = int(t_state.get("learn_steps", 0))
                rounds = int(t_state.get("round_count", 0))
            except Exception:
                pass

        is_finished = (
            (rounds >= required_learn_steps)
            or (steps >= required_learn_steps)
            or (diversity_path.exists() and (rounds >= required_learn_steps - 100 or steps >= required_learn_steps - 100))
        )

        return is_finished, steps

    @staticmethod
    def get_training_status(checkpoint_dir: str | Path, required_learn_steps: int = 10_000) -> dict:
        """
        Retrieve structured training progress info for a checkpoint directory.
        """
        checkpoint_dir = Path(checkpoint_dir)
        summary_path = checkpoint_dir / "latest_summary.json"
        diversity_path = checkpoint_dir / "diversity_summary.json"

        if not checkpoint_dir.exists():
            return {
                "checkpoint_dir": str(checkpoint_dir),
                "exists": False,
                "status": "NOT_STARTED",
                "completed": False,
                "learn_steps": 0,
                "required_learn_steps": required_learn_steps,
                "episodes": 0,
                "rounds": 0,
                "total_time_seconds": 0.0,
                "total_training_time_seconds": 0.0,
            }

        learn_steps = 0
        episodes = 0
        rounds = 0
        total_time = 0.0

        if summary_path.exists():
            try:
                with open(summary_path, "r") as f:
                    data = json.load(f)
                trainer_data = data.get("trainer", {})
                timing_data = data.get("timing", {})
                learn_steps = int(trainer_data.get("learn_steps", timing_data.get("learn_steps", 0)))
                episodes = int(trainer_data.get("episodes", timing_data.get("episodes", 0)))
                rounds = int(timing_data.get("rounds", 0))
                total_time = float(timing_data.get("total_training_time_seconds", 0.0))
            except Exception:
                pass
        elif (checkpoint_dir / "latest_checkpoint.pt").exists():
            try:
                ckpt = torch.load(checkpoint_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
                t_state = ckpt.get("trainer", {})
                learn_steps = int(t_state.get("learn_steps", 0))
                episodes = int(t_state.get("episode_count", 0))
                rounds = int(t_state.get("round_count", 0))
                total_time = float(t_state.get("total_training_time_seconds", 0.0))
            except Exception:
                pass

        completed = (
            (rounds >= required_learn_steps)
            or (learn_steps >= required_learn_steps)
            or (diversity_path.exists() and (rounds >= required_learn_steps - 100 or learn_steps >= required_learn_steps - 100))
        )
        status = "COMPLETED" if completed else ("INCOMPLETE" if (learn_steps > 0 or rounds > 0) else "EMPTY_DIR")

        return {
            "checkpoint_dir": str(checkpoint_dir),
            "exists": True,
            "status": status,
            "completed": completed,
            "learn_steps": learn_steps,
            "required_learn_steps": required_learn_steps,
            "episodes": episodes,
            "rounds": rounds,
            "total_time_seconds": total_time,
            "total_training_time_seconds": total_time,
        }


    