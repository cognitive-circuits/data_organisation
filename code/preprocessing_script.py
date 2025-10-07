# Imports

from pathlib import Path
from types import SimpleNamespace
import preprocessing.preprocess_data as pp

# %% Specify paths to directories and files.

paths = SimpleNamespace(
    raw_data=Path("..", "data", "raw"),
    processed_data=Path("..", "data", "processed"),
    plots=Path("..", "plots"),
    subjects_info=Path("..", "data", "raw", "subjects_info.tsv"),
)

# %% Run preprocessing

trial_events = {
    "initiation": ("choice_state", "forced_choice_left", "forced_choice_right"),
    "choice": ("chose_left", "chose_right"),
}

pp.preprocess_data(paths, trial_events)
