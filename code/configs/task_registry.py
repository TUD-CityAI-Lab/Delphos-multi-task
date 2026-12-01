from mdp.task import Task
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# List of task configurations intended for multi-task RL training
TASKS: list[Task] = [
    Task.from_yaml(0, PROJECT_ROOT.parent / "dataset/dataset_1/dataset.yaml"), # ApolloModeChoice
    Task.from_yaml(1, PROJECT_ROOT.parent / "dataset/dataset_2/dataset.yaml"), # ApolloRouteChoice
    Task.from_yaml(2, PROJECT_ROOT.parent / "dataset/dataset_3/dataset.yaml"), # Decisions
    Task.from_yaml(3, PROJECT_ROOT.parent / "dataset/dataset_5/dataset.yaml"), # 1987_NL_VoT
    Task.from_yaml(4, PROJECT_ROOT.parent / "dataset/dataset_6/dataset.yaml"), # 2009_Norway_VoT
    Task.from_yaml(5, PROJECT_ROOT.parent / "dataset/dataset_7/dataset.yaml"), # 2013_Arentze
    Task.from_yaml(6, PROJECT_ROOT.parent / "dataset/dataset_8/dataset.yaml"), # 2014_spain_parkingChoice
    Task.from_yaml(7, PROJECT_ROOT.parent / "dataset/dataset_9/dataset.yaml"), # 2018 LPMC
    Task.from_yaml(8, PROJECT_ROOT.parent / "dataset/dataset_10/dataset.yaml"), # 2018_Optima
    Task.from_yaml(9, PROJECT_ROOT.parent / "dataset/dataset_11/dataset.yaml"), # 2019_vanCranenburgh
    Task.from_yaml(10, PROJECT_ROOT.parent / "dataset/dataset_12/dataset.yaml"), # BenAkiva1993
    Task.from_yaml(11, PROJECT_ROOT.parent / "dataset/dataset_13/dataset.yaml"), # ForinashKoppelman1993
    Task.from_yaml(12, PROJECT_ROOT.parent / "dataset/dataset_14/dataset.yaml"), # JaraHenriquez2025
    Task.from_yaml(13, PROJECT_ROOT.parent / "dataset/dataset_15/dataset.yaml"), # KiM2024_SP1_VTT
    Task.from_yaml(14, PROJECT_ROOT.parent / "dataset/dataset_16/dataset.yaml"), # KiM2024_SP3A_Transfers
    Task.from_yaml(15, PROJECT_ROOT.parent / "dataset/dataset_17/dataset.yaml"), # KiM2024_SP4A_Crowding
    Task.from_yaml(16, PROJECT_ROOT.parent / "dataset/dataset_18/dataset.yaml"), # Tzouras2025
    Task.from_yaml(17, PROJECT_ROOT.parent / "dataset/dataset_19/dataset.yaml"), # Jong2014_2009_SP1
    Task.from_yaml(18, PROJECT_ROOT.parent / "dataset/dataset_20/dataset.yaml"), # Jong2014_2011_SP1
    Task.from_yaml(19, PROJECT_ROOT.parent / "dataset/dataset_21/dataset.yaml"), # VanCranenburgh2025
    Task.from_yaml(20, PROJECT_ROOT.parent / "dataset/dataset_22/dataset.yaml"), # Beger2026
]

# List of task configurations reserved for zero-shot and few-shot transfer evaluation
INFERENCE_TASKS: list[Task] = [
    Task.from_yaml(3, PROJECT_ROOT.parent / "dataset/dataset_4/dataset.yaml"), # 2001_Swissmetro
]
