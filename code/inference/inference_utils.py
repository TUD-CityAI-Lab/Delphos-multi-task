"""
inference/inference_utils.py

: author: Gabriel Nova
: date: Oct 2026
: purpose: Shared utilities for inference execution across zero-shot and few-shot paradigms,
           including automated agent re-initialization from checkpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import warnings
from typing import Optional, Union

import numpy as np
import pandas as pd
import torch

from agent.delphos import Delphos
from agent.delphos_dqn import DelphosDQN
from agent.encoder import ZStateConfig
from agent.replay_buffer import make_replay_buffer
from mdp.action import ActionSpace
from mdp.catalogue import Catalogue
from mdp.runtime import build_runtimes
from mdp.state import Specification
from mdp.task import Task
from trainer.trainer import Trainer

__all__ = [
    "generate_episode_with_strategy",
    "load_all_tasks",
    "get_inference_task",
    "setup_inference_trainer",
    "save_inference_run",
    "build_pareto_front",
    "pareto_plot",
    "pareto_plot_zoom",
    "plot_out_of_sample_pareto",
]


def generate_episode_with_strategy(
    trainer: Trainer,
    runtime,
    strategy: str,
    epsilon: float = 0.10,
    temperature: float = 1.0,
    top_k: int = 5,
):
    """
    Generates an episode using the specified strategy.

    Supported Strategies:
        - 'greedy'
        - 'stochastic'
        - 'boltzmann'
        - 'topk'
    """
    strategy = strategy.lower()
    if strategy == "greedy":
        return trainer.generate_episode(runtime=runtime, epsilon=0.0, boltzmann=False)
    if strategy == "stochastic":
        return trainer.generate_episode(runtime=runtime, epsilon=epsilon, boltzmann=False)
    if strategy == "boltzmann":
        return trainer.generate_episode(runtime=runtime, epsilon=0.0, boltzmann=True, temperature=temperature)
    if strategy == "topk":
        return trainer.generate_episode_topk(runtime=runtime, k=top_k, temperature=temperature)
    raise ValueError(f"Unknown strategy '{strategy}'. Expected greedy, stochastic, boltzmann, or topk.")


def _find_project_root() -> Path:
    """Locate the project root directory containing 'dataset' and 'checkpoints'."""
    code_dir = Path(__file__).resolve().parents[1]
    return code_dir.parent


def load_all_tasks(project_root: Optional[Path] = None) -> list[Task]:
    """Load all dataset YAML files in order from the dataset folder."""
    if project_root is None:
        project_root = _find_project_root()
    dataset_dir = Path(project_root) / "dataset"
    task_yamls = sorted(
        dataset_dir.glob("dataset_*/dataset.yaml"),
        key=lambda p: int(p.parent.name.split("_")[1]),
    )
    return [Task.from_yaml(idx, p) for idx, p in enumerate(task_yamls)]


def get_inference_task(
    name_or_id: Union[str, int] = "swissmetro",
    project_root: Optional[Path] = None,
) -> Task:
    """
    Convenience function to retrieve a specific Task by name or index.

    Supported names:
        - 'swissmetro' -> Task 3 (dataset_4: 2001_swissmetro_formatted.csv)
        - 'decisions'  -> Task 2 (dataset_3: decisions_modechoice_formatted.csv)
        - 'gonzalez'   -> Task 21 (dataset_22: gonzalez_dataset_formatted.csv)
    """
    if project_root is None:
        project_root = _find_project_root()

    all_tasks = load_all_tasks(project_root)

    if isinstance(name_or_id, int):
        if name_or_id < 0 or name_or_id >= len(all_tasks):
            raise IndexError(f"Task index {name_or_id} out of range [0, {len(all_tasks)-1}].")
        return all_tasks[name_or_id]

    name_lower = str(name_or_id).strip().lower()
    if name_lower == "swissmetro":
        return all_tasks[3]
    if name_lower == "decisions":
        return all_tasks[2]
    if name_lower == "gonzalez":
        return all_tasks[21]

    # Search by task name in loaded tasks
    for task in all_tasks:
        if task.name.lower() == name_lower:
            return task

    raise ValueError(f"Could not find task '{name_or_id}'. Expected 'swissmetro', 'decisions', or an integer index.")


def setup_inference_trainer(
    checkpoint_path: Union[str, Path],
    linear_additive: bool = True,
    device: str = "cpu",
    seed: int = 42,
    project_root: Optional[Path] = None,
) -> tuple[Trainer, Catalogue, list[Task]]:
    """
    Re-initialize the agent and Trainer directly from a checkpoint file or folder.

    Args:
        checkpoint_path: Path to checkpoint .pt file or directory containing latest_checkpoint.pt.
        linear_additive: Whether linear-additive action spaces are used.
        device: Torch device ("cpu" or "cuda").
        seed: Random seed for initialization.
        project_root: Optional path to project root.

    Returns:
        tuple[Trainer, Catalogue, list[Task]]: Fully initialized Trainer with loaded weights,
            the global Catalogue, and the full list of tasks.
    """
    if project_root is None:
        project_root = _find_project_root()
    else:
        project_root = Path(project_root)

    cp_path = Path(checkpoint_path)
    if not cp_path.is_absolute():
        cp_path = (project_root / cp_path).resolve()

    if cp_path.is_dir():
        candidate = cp_path / "latest_checkpoint.pt"
        if candidate.exists():
            cp_path = candidate
        else:
            pt_files = sorted(cp_path.glob("*.pt"), key=lambda p: p.stat().st_mtime)
            if pt_files:
                cp_path = pt_files[-1]
            else:
                raise FileNotFoundError(f"No checkpoint .pt files found in directory: {cp_path}")

    if not cp_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {cp_path}")

    # 1. Load tasks and build shared catalogue
    all_tasks = load_all_tasks(project_root)
    _, catalogue = build_runtimes(all_tasks, linear_additive=linear_additive, device=device)
    spec_mgr = Specification(catalogue=catalogue, device=device)
    action_space = ActionSpace(all_tasks[0], catalogue, spec_mgr, linear_additive=linear_additive, device=device)

    # 2. Re-create agent architecture matching catalogue
    is_dqn = "dqn_" in cp_path.name.lower() or "dqn_" in cp_path.parent.name.lower()
    if is_dqn:
        agent = DelphosDQN(
            num_actions=action_space.n_actions,
            z_cfg=ZStateConfig(
                K=catalogue.n_attributes,
                T=catalogue.n_transformations,
                G=catalogue.n_tastes,
                C=catalogue.n_covariates,
                context_dim=0,
                head_flag=False,
            ),
            encoder_kind="onehot",
        )
    else:
        agent = Delphos(
            num_actions=action_space.n_actions,
            z_cfg=ZStateConfig(
                K=catalogue.n_attributes,
                T=catalogue.n_transformations,
                G=catalogue.n_tastes,
                C=catalogue.n_covariates,
                context_dim=catalogue.context_dim,
            ),
        )

    # 3. Instantiate Trainer and load checkpoint weights
    trainer = Trainer(
        agent=agent,
        runtimes={},
        catalogue=catalogue,
        linear_additive=linear_additive,
        replay_buffer=make_replay_buffer(100, "uniform"),
        batch_size=64,
        horizon_kappa=2.0,
        seed=seed,
        checkpoint_dir=cp_path.parent,
    )

    trainer.load_checkpoint(cp_path)
    trainer.agent.inference_mode()
    print(f"Loaded checkpoint successfully: {cp_path.parent.name}/{cp_path.name}")
    return trainer, catalogue, all_tasks


# ==============================================================================
# Publication Style Settings & Pareto Front Design
# ==============================================================================

def set_publication_style() -> None:
    """Set publication style parameters for matplotlib figures."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman", "serif"],
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.grid": False,
        "grid.alpha": 0.4,
        "grid.linestyle": "--",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "lines.linewidth": 1.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def build_pareto_front(
    df: pd.DataFrame,
    ll_col: str = "negLLout",
    k_col: str = "numParams",
) -> pd.DataFrame:
    """
    Compute the Pareto front: minimise negative LLout and numParams.

    Sorts first by complexity ascending, then negative log-likelihood ascending,
    identifying points that strictly improve upon the minimum LL seen so far.
    """
    if df.empty:
        return pd.DataFrame()

    frame = df.copy()
    if ll_col not in frame.columns and "LLout" in frame.columns:
        frame[ll_col] = -pd.to_numeric(frame["LLout"], errors="coerce")
    if k_col not in frame.columns and "nFreeParams" in frame.columns:
        frame[k_col] = frame["nFreeParams"]

    frame[k_col] = pd.to_numeric(frame[k_col], errors="coerce")
    frame[ll_col] = pd.to_numeric(frame[ll_col], errors="coerce")
    frame = frame.dropna(subset=[k_col, ll_col])

    if frame.empty:
        return pd.DataFrame()

    df_sorted = frame.sort_values(by=[k_col, ll_col], ascending=[True, True])
    pareto_front = []
    min_ll_seen = np.inf

    for _, row in df_sorted.iterrows():
        if row[ll_col] < min_ll_seen:
            pareto_front.append(row)
            min_ll_seen = row[ll_col]

    return pd.DataFrame(pareto_front)


def pareto_plot(
    df: pd.DataFrame,
    df_pareto: pd.DataFrame,
    idx_aic: Any,
    idx_ll: Any,
    seed: Any,
    output_dir: Optional[Union[str, Path]] = None,
) -> None:
    """
    Standard Pareto front scatter plot with parameter guidelines and optimal markers.
    Saves both PDF and PNG to output_dir or current working directory.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("matplotlib not installed; skipping pareto_plot.")
        return

    if df.empty:
        return

    set_publication_style()
    fig, ax = plt.subplots(figsize=(9, 6))

    # Vertical guidelines per parameter count
    for k in sorted(df["numParams"].dropna().unique()):
        ax.axvline(k, color="0.9", lw=0.5, zorder=0)

    # Candidates (dominated)
    ax.scatter(df["numParams"], df["negLLout"], s=10, c="0.5", marker=".", label="Candidates", zorder=1)

    # Pareto front
    if not df_pareto.empty:
        ax.scatter(df_pareto["numParams"], df_pareto["negLLout"], s=70, c="k", marker="*", label="Pareto front", zorder=3)

    # Identify optimal models
    if idx_ll is not None and idx_ll in df.index:
        ax.scatter(df.loc[idx_ll]["numParams"], df.loc[idx_ll]["negLLout"], s=150, facecolors="white", edgecolors="tab:blue", linewidths=2.5, marker="o", label="Best LL", zorder=4)
    if idx_aic is not None and idx_aic in df.index:
        ax.scatter(df.loc[idx_aic]["numParams"], df.loc[idx_aic]["negLLout"], s=150, facecolors="white", edgecolors="tab:green", linewidths=2.5, marker="o", label="Best AIC", zorder=4)

    ax.set_xlabel("Number of parameters")
    ax.set_ylabel("Negative Loglikelihood")
    ax.legend(frameon=False, loc="upper right")
    plt.tight_layout()

    out_folder = Path(output_dir) if output_dir else Path(".")
    out_folder.mkdir(parents=True, exist_ok=True)
    pdf_path = out_folder / f"Pareto_Front_{seed}.pdf"
    png_path = out_folder / f"Pareto_Front_{seed}.png"

    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.savefig(png_path, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def pareto_plot_zoom(
    df: pd.DataFrame,
    df_pareto: pd.DataFrame,
    idx_aic: Any,
    idx_ll: Any,
    seed: Any,
    output_dir: Optional[Union[str, Path]] = None,
) -> None:
    """
    Pareto front plot with frontier connecting line and inset zoom window.
    Saves both PDF and PNG to output_dir or current working directory.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("matplotlib not installed; skipping pareto_plot_zoom.")
        return

    if df.empty or df_pareto.empty:
        return

    set_publication_style()
    fig, ax = plt.subplots(figsize=(9, 6))

    for k in sorted(df["numParams"].dropna().unique()):
        ax.axvline(k, color="0.9", lw=0.5, zorder=0)

    # Candidates
    ax.scatter(df["numParams"], df["negLLout"], s=10, c="0.5", marker=".", label="Candidates", zorder=1)

    # Pareto front connected line and points
    df_pareto_sorted = df_pareto.sort_values("numParams")
    ax.scatter(df_pareto_sorted["numParams"], df_pareto_sorted["negLLout"], s=70, c="k", marker="*", label="Pareto front", zorder=3)
    ax.plot(df_pareto_sorted["numParams"], df_pareto_sorted["negLLout"], c="k", linestyle="-", zorder=2)

    # Best LL & Best AIC with formatted values in label
    if idx_ll is not None and idx_ll in df.index:
        ll_val = float(df.loc[idx_ll]["negLLout"])
        ax.scatter(df.loc[idx_ll]["numParams"], df.loc[idx_ll]["negLLout"], s=80, facecolors="white", edgecolors="tab:blue", linewidths=2.5, marker="o", label=f"Best LL ({ll_val:.1f})", zorder=4)

    if idx_aic is not None and idx_aic in df.index:
        aic_val = float(df.loc[idx_aic]["AIC"]) if "AIC" in df.columns and pd.notna(df.loc[idx_aic]["AIC"]) else float(df.loc[idx_aic]["negLLout"])
        ax.scatter(df.loc[idx_aic]["numParams"], df.loc[idx_aic]["negLLout"], s=80, facecolors="white", edgecolors="tab:green", linewidths=2.5, marker="o", label=f"Best AIC ({aic_val:.1f})", zorder=4)

    ax.set_xlabel("Number of parameters")
    ax.set_ylabel("Negative Loglikelihood")
    ax.legend(frameon=True, loc="upper right")

    # --- INSET PLOT FOR ZOOM ---
    axins = ax.inset_axes([0.53, 0.3, 0.45, 0.45])

    axins.scatter(df["numParams"], df["negLLout"], s=10, c="0.5", marker=".", zorder=1)
    axins.scatter(df_pareto_sorted["numParams"], df_pareto_sorted["negLLout"], s=70, c="k", marker="*", zorder=3)
    axins.plot(df_pareto_sorted["numParams"], df_pareto_sorted["negLLout"], c="k", linestyle="-", zorder=2)

    if idx_ll is not None and idx_ll in df.index:
        axins.scatter(df.loc[idx_ll]["numParams"], df.loc[idx_ll]["negLLout"], s=150, facecolors="white", edgecolors="tab:blue", linewidths=2.5, marker="o", zorder=4)
    if idx_aic is not None and idx_aic in df.index:
        axins.scatter(df.loc[idx_aic]["numParams"], df.loc[idx_aic]["negLLout"], s=150, facecolors="white", edgecolors="tab:green", linewidths=2.5, marker="o", zorder=4)

    # Determine limits for inset zoom
    x1, x2 = 20, 85
    pareto_mask = (df_pareto_sorted["numParams"] >= x1) & (df_pareto_sorted["numParams"] <= x2)
    if not pareto_mask.any():
        p_min, p_max = float(df_pareto_sorted["numParams"].min()), float(df_pareto_sorted["numParams"].max())
        x1, x2 = max(0, p_min - 2), p_max + 2
        pareto_mask = pd.Series(True, index=df_pareto_sorted.index)

    if pareto_mask.any():
        y1 = float(df_pareto_sorted.loc[pareto_mask, "negLLout"].min())
        y2 = float(df_pareto_sorted.loc[pareto_mask, "negLLout"].max())
        y_pad = (y2 - y1) * 0.5 if y2 != y1 else 100.0
        axins.set_xlim(x1, x2)
        axins.set_ylim(y1 - y_pad / 2, y2 + y_pad)
        indicator = ax.indicate_inset_zoom(axins, edgecolor="gray")
        if hasattr(indicator, "rectangle"):
            indicator.rectangle.set_visible(False)
        elif isinstance(indicator, (list, tuple)) and len(indicator) > 0:
            indicator[0].set_visible(False)
    else:
        axins.remove()

    plt.tight_layout()

    out_folder = Path(output_dir) if output_dir else Path(".")
    out_folder.mkdir(parents=True, exist_ok=True)
    pdf_path = out_folder / f"Pareto_Front_zoom_{seed}.pdf"
    png_path = out_folder / f"Pareto_Front_zoom_{seed}.png"

    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.savefig(png_path, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_out_of_sample_pareto(
    held_out_df: pd.DataFrame,
    output_base: Union[str, Path],
    title: Optional[str] = None,
) -> None:
    """
    Plot and save out-of-sample held-out performance and generalization gap (both .png and .pdf).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("matplotlib not installed; skipping plot_out_of_sample_pareto.")
        return

    if held_out_df is None or held_out_df.empty:
        return

    out_base = Path(output_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)

    frame = held_out_df.copy()
    comp_col = "numParams" if "numParams" in frame.columns else "nFreeParams"
    if comp_col not in frame.columns or "LLout_train" not in frame.columns or "LLout_test" not in frame.columns:
        return

    frame = frame.sort_values(comp_col)
    set_publication_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)

    # Panel 1: In-sample vs Out-of-sample LLout
    ax1.plot(frame[comp_col], frame["LLout_train"], marker="o", color="#2ecc71", linewidth=1.6, label="Train LL (In-Sample 80%)")
    ax1.plot(frame[comp_col], frame["LLout_test"], marker="s", color="#3498db", linewidth=1.6, label="Test LL (Held-Out 20%)")
    ax1.set_xlabel("Number of parameters", fontsize=10)
    ax1.set_ylabel("Log-Likelihood (LLout)", fontsize=10)
    ax1.set_title("Pareto Front Generalization", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(frameon=True, fontsize=8)

    # Panel 2: Generalization Gap
    if "generalization_gap" in frame.columns:
        ax2.plot(frame[comp_col], frame["generalization_gap"], marker="^", color="#e74c3c", linewidth=1.6, label="Generalization Gap (Train - Test)")
        ax2.set_xlabel("Number of parameters", fontsize=10)
        ax2.set_ylabel("LLout_train - LLout_test", fontsize=10)
        ax2.set_title("Generalization Gap vs Complexity", fontsize=10, fontweight="bold")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(frameon=True, fontsize=8)

    if title:
        fig.suptitle(title, fontsize=11, fontweight="bold", y=1.02)

    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def clean_non_pareto_outputs(
    output_dir: Union[str, Path],
    pareto_df: pd.DataFrame,
) -> int:
    """
    Delete Apollo output files (_output.txt, _estimates.csv, .rds, etc.) for any model
    not in the Pareto front from output_dir, retaining only the actual Apollo files for
    Pareto-optimal specifications.
    """
    out_dir = Path(output_dir)
    if not out_dir.exists():
        return 0

    key_col = "specification_key" if "specification_key" in pareto_df.columns else "specification"
    pareto_keys = set(pareto_df[key_col].dropna().unique())

    deleted = 0
    suffixes = ("_output.txt", "_estimates.csv", "_model.rds", ".rds", "_covar.csv", "_corr.csv")

    for file_path in out_dir.iterdir():
        if not file_path.is_file():
            continue
        name = file_path.name
        for suf in suffixes:
            if name.endswith(suf):
                spec = name[:-len(suf)]
                if spec not in pareto_keys:
                    file_path.unlink()
                    deleted += 1
                break

    if deleted > 0:
        print(f"Cleaned {deleted} non-Pareto Apollo output file(s). Retained {len(pareto_keys)} Pareto model output(s).")
    return deleted


def save_inference_run(
    results_df: pd.DataFrame,
    held_out_df: Optional[pd.DataFrame] = None,
    attempts_df: Optional[pd.DataFrame] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    task_name: str = "task",
    strategy: str = "greedy",
    extra_metadata: Optional[dict[str, Any]] = None,
    save_plots: bool = True,
) -> Path:
    """
    Save inference results, Pareto front, held-out evaluation tables, summary JSON,
    and publication-quality Pareto front figures matching the Delphos publication styling.

    Returns the directory path where results were written.
    """
    if output_dir is not None:
        out_dir = Path(output_dir)
    elif checkpoint_path is not None:
        cp_dir = Path(checkpoint_path).parent if Path(checkpoint_path).is_file() else Path(checkpoint_path)
        out_dir = cp_dir / "inference_results" / task_name.lower() / strategy.lower()
    else:
        out_dir = Path("inference_results") / task_name.lower() / strategy.lower()

    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure negLLout is present in results_df
    df_save = results_df.copy()
    if not df_save.empty:
        if "negLLout" not in df_save.columns and "LLout" in df_save.columns:
            df_save["negLLout"] = -pd.to_numeric(df_save["LLout"], errors="coerce")
        if "numParams" not in df_save.columns and "nFreeParams" in df_save.columns:
            df_save["numParams"] = df_save["nFreeParams"]

    # 1. Full results (dominated + non-dominated)
    results_csv = out_dir / "zero_shot_results.csv"
    df_save.to_csv(results_csv, index=False)

    # 2. Pareto front
    pareto_df = build_pareto_front(df_save, ll_col="negLLout", k_col="numParams") if not df_save.empty else pd.DataFrame()
    if not pareto_df.empty:
        pareto_df.to_csv(out_dir / "pareto_front.csv", index=False)
    elif "is_pareto" in df_save.columns:
        pareto_fallback = df_save[df_save["is_pareto"]].copy()
        if not pareto_fallback.empty:
            pareto_fallback.to_csv(out_dir / "pareto_front.csv", index=False)
            pareto_df = pareto_fallback

    # Clean non-Pareto Apollo output files if any exist in out_dir
    if not pareto_df.empty:
        clean_non_pareto_outputs(out_dir, pareto_df)

    # 3. Held-out evaluation
    if held_out_df is not None and not held_out_df.empty:
        held_out_df.to_csv(out_dir / "pareto_held_out.csv", index=False)

    # 4. Attempt log
    if attempts_df is not None and not attempts_df.empty:
        attempts_df.to_csv(out_dir / "zero_shot_attempts.csv", index=False)

    # 5. Publication Figures (Exact user design)
    if save_plots and not df_save.empty:
        cfg_seed = extra_metadata.get("configuration_id", strategy) if extra_metadata else strategy

        # Compute optimal indices for Pareto plot
        idx_ll = df_save["negLLout"].idxmin() if "negLLout" in df_save and df_save["negLLout"].notna().any() else None
        idx_aic = df_save["AIC"].idxmin() if "AIC" in df_save and df_save["AIC"].notna().any() else None

        # Standard Pareto front plot
        pareto_plot(
            df=df_save,
            df_pareto=pareto_df,
            idx_aic=idx_aic,
            idx_ll=idx_ll,
            seed=cfg_seed,
            output_dir=out_dir,
        )

        # Zoomed Pareto front plot with inset
        pareto_plot_zoom(
            df=df_save,
            df_pareto=pareto_df,
            idx_aic=idx_aic,
            idx_ll=idx_ll,
            seed=cfg_seed,
            output_dir=out_dir,
        )

        # Held-out evaluation plot
        if held_out_df is not None and not held_out_df.empty:
            plot_out_of_sample_pareto(
                held_out_df=held_out_df,
                output_base=out_dir / "pareto_held_out",
                title=f"Out-of-Sample Evaluation — {task_name.capitalize()} ({cfg_seed})",
            )

    # 6. Summary JSON
    n_converged = int(df_save.get("is_converged", False).sum())
    n_attempts = int(df_save.attrs.get("attempts", len(df_save)))
    best_train_ll = float(df_save["LLout"].max()) if "LLout" in df_save and df_save["LLout"].notna().any() else None
    best_test_ll = float(held_out_df["LLout_test"].max()) if (held_out_df is not None and not held_out_df.empty and "LLout_test" in held_out_df and held_out_df["LLout_test"].notna().any()) else None

    summary = {
        "checkpoint": str(checkpoint_path) if checkpoint_path else "unknown",
        "task_name": task_name,
        "strategy": strategy,
        "elapsed_seconds": df_save.attrs.get("elapsed_seconds"),
        "elapsed_simulated_seconds": df_save.attrs.get("elapsed_simulated_seconds"),
        "elapsed_wall_seconds": df_save.attrs.get("elapsed_wall_seconds"),
        "total_cpu_seconds": df_save.attrs.get("total_cpu_seconds"),
        "unseen_models_estimated": df_save.attrs.get("unseen_models_estimated"),
        "cached_models_retrieved": df_save.attrs.get("cached_models_retrieved"),
        "max_time_hours": df_save.attrs.get("max_time_hours"),
        "max_time_seconds": df_save.attrs.get("max_time_seconds"),
        "target_converged_models": df_save.attrs.get("target_converged_models"),
        "stopped_by_time": bool(df_save.attrs.get("stopped_by_time", False)),
        "attempts_used": n_attempts,
        "converged_models": n_converged,
        "unique_models": len(df_save),
        "pareto_models": len(pareto_df),
        "best_train_LLout": best_train_ll,
        "best_test_LLout": best_test_ll,
    }
    if extra_metadata:
        summary.update(extra_metadata)

    with open(out_dir / "inference_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print(f"\nResults saved to: {out_dir}")
    print(f"  Converged models: {n_converged}")
    print(f"  Pareto front models: {len(pareto_df)}")
    if best_train_ll is not None:
        print(f"  Best Train LLout: {best_train_ll:.2f}")
    if best_test_ll is not None:
        print(f"  Best Test  LLout: {best_test_ll:.2f}")

    return out_dir
