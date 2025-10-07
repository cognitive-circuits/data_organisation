"""Functions for converting raw data into processed data."""

import json
import numpy as np
import pandas as pd
import logging
from pathlib import Path
from enum import Enum
from datetime import datetime

from . import photometry_data_import as pi
from .rsync import Rsync_aligner
from .utility import save_json, save_multiindex_df

# Pre-processing functions.


def preprocess_data(paths, trial_events, trial_responses=None, session_ids=None, skip_processed=False):
    """Preprocess a dataset by applying the following steps:

    1. Identify which photometry data file corresponds to which pyControl data file by
    matching subject ID and finding the closest start times.

    2. Iterate over sessions loading, preprocessing and syncronising the data.  The processed
    data is organised as folder structure: processed_data_dir/subject_dir/session_dir.
    Each indiviual session directory contains the following files:

        session_info.json    : dictionary with summary information about the session.
        events.htsv          : table containing pyControl events and state entries and correponding times.
        trials.htsv          : table with rows corresponding to trials of the pyControl task.
        variables.json       : dictionary with values of all pyControl task variables at the end of the session.
        photometry_info.json : dictionary with photometry acqusition parameters.
        dlight.signal.npy    : numpy array with the preprocessed photometry signal.
        dlight.times.npy     : numpy array with the times of each photometry signal sample.

    All times in processed data files are in seconds since the start the pyControl session.

    Parameters:
        paths : Paths to directories and files needed for preprocessing.
        trial_events : dict indicating which trial event times should be recorded in the trials dataframe
                       see docstring for _add_trial_times() for more information.
        trial_responses : dict indicating which trial response times should be recorded in the trials
                         dataframe, see docstring for _add_trial_times() for more information.
        session_ids : List of sessions to process, if None then all sessions in paths.raw_data will be processed.
        skip_processed : set True to skip any sessions which are already in processed_data_dir
    """
    # Setup Error logging.
    logging.basicConfig(
        level=logging.ERROR,
        handlers=[logging.FileHandler(Path(paths.processed_data, "ErrorLog.txt"), delay=True, mode="w")],
        format="\n\n%(message)s",
    )
    # Find corresponding pyControl and pyPhotometry files.
    filepaths_df = find_matching_files(paths.raw_data)
    filepaths_df.to_csv(Path(paths.raw_data, "session_filepaths.tsv"), sep="\t", index=False)
    # Make sessions_info_df
    sessions_info_df = make_sessions_info_df(filepaths_df, paths.processed_data)
    # Load subjects info.
    subjects_info = pd.read_csv(paths.subjects_info, sep="\t", index_col="subject")
    # Make photometry preprocessing plots directory if it does not exist.
    photo_plots_dir = Path(paths.plots, "photometry_preprocessing")  # Save dir for photometry preprocessing plots.
    photo_plots_dir.mkdir(exist_ok=True, parents=True)
    # Iterate over sessions, processing data and recording any errors.
    processing_errors = pd.DataFrame(columns=["error_type"], index=pd.Index([], name="session_id"))
    for session_info in sessions_info_df.itertuples(index=False):
        subject_info = subjects_info.loc[session_info.subject]
        # Check whether to process session.
        if session_ids and session_info.id not in session_ids:
            continue  # Skip as not in specified set of sessions to process.
        if skip_processed and session_info.save_dir.exists():
            continue  # Skip session as already processed.
        # Process session and store whether processing was successful.
        status = preprocess_session(session_info, subject_info, photo_plots_dir, trial_events, trial_responses)
        print(" : " + status.name)
        if not status == Status.OK:
            processing_errors.loc[session_info.id] = status.name
    # Save and print details of any error sessions.
    if not processing_errors.empty:
        print(f"Processing errors occured for sessions: \n\n{processing_errors}")
        processing_errors.to_csv(Path(paths.processed_data, "Error_sessions.csv"))


def make_sessions_info_df(filepaths_df, processed_data_dir):
    """Generate a dataframe with one row per session, containing the raw-data filepaths
    and additional information about the session."""
    subject_dfs = []
    for subject in sorted(set(filepaths_df["subject"])):
        # Select subject's sessions and generate additional info needed for each session.
        subject_sessions_df = filepaths_df[filepaths_df.subject == subject]
        subject_sessions_df = subject_sessions_df.sort_values("datetime").reset_index(drop=True)
        start_date = min(subject_sessions_df.datetime).date()
        subject_sessions_df["number"] = subject_sessions_df.index + 1  # Session numbers.
        # Day number relative to first day of training.
        subject_sessions_df["experiment_day"] = subject_sessions_df.datetime.apply(
            lambda dt: (dt.date() - start_date).days + 1
        )
        # Day number excluding days off.
        subject_sessions_df["training_day"] = (
            np.searchsorted(subject_sessions_df["experiment_day"].unique(), subject_sessions_df["experiment_day"]) + 1
        )
        # Session's processed data path.
        subject_sessions_df["save_dir"] = [
            Path(processed_data_dir, subject, dt.strftime("%Y-%m-%d-%H%M%S")) for dt in subject_sessions_df.datetime
        ]
        subject_dfs.append(subject_sessions_df)
    return pd.concat(subject_dfs, axis=0, ignore_index=True)


# Find matching files -----------------------------------------------------------------------------


def find_matching_files(raw_data_dir, max_start_time_diff=3600):
    """For every pycontrol .tsv data file in paths.raw_data/pyControl, find the corresponding
    photometry .ppd data file in paths.raw_data/photometry.

    Matching files are found by matching subject ID and selecting the closest start time.
    Subject ID matches allow photometry subject IDs to have suffixes not present in pyControl
    subject IDs (e.g. to indicate recording hemisphere).  The maximum start time difference in
    seconds that will be considered a match is specified by the max_start_time_diff parameter.
    """
    pycontrol_dir = Path(raw_data_dir, "pycontrol")
    photometry_dir = Path(raw_data_dir, "photometry")
    # Find corresponding pyControl and photometry files.
    pycontrol_fileinfo_df = _get_file_info(pycontrol_dir, ".tsv")
    photometry_fileinfo_df = _get_file_info(photometry_dir, ".ppd")
    filepaths_df = pycontrol_fileinfo_df.loc[:, ("subject", "datetime", "filepath")]
    filepaths_df.rename(columns={"filepath": "pycontrol_filepath"}, inplace=True)
    for subject in set(filepaths_df["subject"]):
        subj_photo_info = photometry_fileinfo_df[photometry_fileinfo_df["subject"].str.startswith(subject)]
        if subj_photo_info.empty:
            continue  # No photometry files found for this subject.
        for i, row in filepaths_df.iterrows():
            # Find photometry file with same subject and closest start date-time.
            if row.subject == subject:
                closest_ind = (subj_photo_info["datetime"] - row.datetime).abs().idxmin()
                photo_row = subj_photo_info.loc[closest_ind, :]
                if abs((row.datetime - photo_row.datetime).total_seconds()) < max_start_time_diff:
                    filepaths_df.loc[i, "photometry_filepath"] = photo_row.filepath
    filepaths_df["id"] = filepaths_df.pycontrol_filepath.apply(lambda p: p.stem)  # Session unique ID.
    return filepaths_df


def _get_file_info(data_dir, filetype):
    """Given a target data directory and file extension, make a dataframe containing the file paths,
    subject IDs and datetimes of the data files.
    Assumes file names are of format: 'subject_ID-datetime_string.filetype'
    """
    filepaths = [filepath for filepath in data_dir.iterdir() if filepath.suffix == filetype]
    subject_ids = [filepath.stem.split("-")[0] for filepath in filepaths]
    datetime_strings = [filepath.stem.split("-", 1)[1] for filepath in filepaths]
    datetimes = [datetime.strptime(datetime_string, "%Y-%m-%d-%H%M%S") for datetime_string in datetime_strings]
    return pd.DataFrame({"filepath": filepaths, "subject": subject_ids, "datetime": datetimes})


# Preprocess session -----------------------------------------------------------------------------


class Status(Enum):
    """Enum for representing the preprocessing status of each session."""

    OK = 1  # Preprocessing successful
    PYCONTROL_LOAD_ERROR = 2  # Error reading pycontrol file.
    PHOTO_MISSING_ERROR = 3  # No photometry file found for session.
    PHOTO_LOAD_ERROR = 4  # Error reading photometry file.
    PHOTO_PROCESSING_ERROR = 5  # Error preprocessing photometry file.
    PHOTO_SYNC_ERROR = 6  # No sync found between pyControl and photometry data.


def preprocess_session(session_info, subject_info, photo_plots_dir, trial_events=None, trial_responses=None):
    """Preprocess data from a single session by applying the following steps:

        1. Load pyControl data file.

        2. Split pyControl data into a set of simple components and save to processed data folder:
            session_info.json    : dictionary with summary information about the session.
            events.htsv          : table containing pyControl events and state entries and correponding times.
            trials.htsv          : table with rows corresponding to trials of the pyControl task.
            variables.json       : dictionary with values of all pyControl task variables at the end of the session.

        3. Load photometry and preprocess photometry data file using functions from photometry_data_import.

        4. Use sync pulses to compute times of photometry samples in pyControl seconds using Rsync_aligner.

        5. Save photometry data to processed data folder as components:
            photometry_info.json : dictionary with photometry acqusition parameters.
            dlight.signal.npy    : numpy array with the preprocessed photometry signal.
            dlight.times.npy     : numpy array with the times of each photometry signal sample.


    Arguments:
        session_info: Row from sessions_info_df containing raw data file paths and other session information.
        subject_info: Row from subjects_info_df containing information about the subject.
        trial_events: Dict specifying trial events whose times should be added to trials.htsv, see _add_trial_times docstring.
        trial_responses: see_add_trial_times docstring.
    Returns: Status Enum indicating whether session was processed OK and what error occured if not.
    """

    print(f"Preprocessing session: {session_info.id}", end="")

    # Process pyControl data  -----------------------------------------------------------

    try:  #
        session_df = pd.read_csv(session_info.pycontrol_filepath, sep="\t")
    except Exception:
        logging.exception(f"Session ID: {session_info.id}  PYCONTROL_LOAD_ERROR")
        return Status.PYCONTROL_LOAD_ERROR

    # Make info_dict
    info_rows = session_df[session_df.type == "info"]
    info_dict = dict(zip(info_rows.subtype, info_rows.content))
    info_dict["session_id"] = session_info.pycontrol_filepath.stem
    info_dict["experiment_day"] = int(session_info.experiment_day)
    info_dict["training_day"] = int(session_info.training_day)
    info_dict["number"] = int(session_info.number)
    info_dict["genotype"] = subject_info.genotype
    info_dict["subject"] = info_dict.pop("subject_id")  # Rename "subject_ID" field to "subject".
    # Make events_df
    events_df = session_df[session_df.type.isin(["state", "event"]) & (session_df.subtype != "sync")]
    events_df = events_df.drop(columns="subtype").reset_index(drop=True)
    events_df.rename(columns={"content": "name"}, inplace=True)
    # Make trials_df
    trial_rows = session_df[(session_df.type == "variable") & (session_df.subtype == "print")]
    trials_df = pd.DataFrame([json.loads(v) for v in trial_rows.content])
    trials_df = trials_df.rename(columns={"n_trials": "number"})
    if trial_events:
        trials_df = _add_trial_times(events_df, trials_df, trial_events, trial_responses)
    # Make variables_dict.
    vars_row = session_df.loc[(session_df.type == "variable") & (session_df.subtype == "run_end")]
    variables_dict = json.loads(vars_row["content"].values[0])
    # Get sync pulse times.
    sync_pulse_times = session_df.loc[session_df.subtype == "sync", "time"].to_numpy()
    # Save components to processed data folder.
    session_info.save_dir.mkdir(exist_ok=True, parents=True)
    save_json(info_dict, Path(session_info.save_dir, "session_info.json"))
    save_json(variables_dict, Path(session_info.save_dir, "variables.json"))
    events_df.to_csv(Path(session_info.save_dir, "events.htsv"), sep="\t", index=False)
    save_multiindex_df(trials_df, Path(session_info.save_dir, "trials.htsv"))

    # Process photometry data  -----------------------------------------------------------

    if pd.isnull(session_info.photometry_filepath):  # Check photometry filepath exists.
        return Status.PHOTO_MISSING_ERROR

    try:  # Load photometry data
        photo_data = pi.import_ppd(session_info.photometry_filepath, low_pass=None, high_pass=None)
    except Exception:
        logging.exception(f"Session ID: {session_info.id}  PHOTO_LOAD_ERROR")
        return Status.PHOTO_LOAD_ERROR

    try:  # Preprocess photometry data.
        signal = pi.preprocess_data(photo_data, fig_path=Path(photo_plots_dir, f"{session_info.id}.png"))
    except Exception:
        logging.exception(f"Session ID: {session_info.id}  PHOTO_PROCESSING_ERROR")
        return Status.PHOTO_PROCESSING_ERROR

    # Compute times of photometry samples in pyControl seconds.
    sync_pulse_inds = photo_data["pulse_inds_2"]
    try:
        aligner = Rsync_aligner(pulse_times_A=sync_pulse_times, pulse_times_B=sync_pulse_inds)
    except Exception:
        logging.exception(f"Session ID: {session_info.id}  PHOTO_SYNC_ERROR")
        return Status.PHOTO_SYNC_ERROR

    sample_times = aligner.B_to_A(np.arange(len(signal)))

    # Save signals, times and photometry info to processed data folder.
    np.save(Path(session_info.save_dir, "dlight.signal.npy"), signal.astype(np.float32))
    np.save(Path(session_info.save_dir, "dlight.times.npy"), sample_times.astype(np.float32))
    photo_info = {
        "mode": photo_data["mode"],
        "sampling_rate": photo_data["sampling_rate"],
        "LED_current": photo_data["LED_current"],
        "hemisphere": session_info.photometry_filepath.stem.split("-")[0].split("_")[-1],
    }
    save_json(photo_info, Path(session_info.save_dir, "photometry_info.json"))

    return Status.OK


def _add_trial_times(events_df, trials_df, trial_events, trial_responses=None):
    """Add the times of trial events to the trials_df dataframe. Trial events are important time-
    points that occur once each trial, which may be used e.g. for aligning neural activity during
    analysis. For example, in a reversal learning task they could be the time the subject initiated
    the trial and the time they made the choice.  A given trial event might correspond to different
    pyControl events or state entries on different trials, for example the time of the choice might
    be indicated by entry into either a reward or no reward state (see below). Trial event times are
    added to the trials_df Dataframe as MultiIndexed columns, such that the times of a trial event
    called 'choice' can be accessed using trials_df.times.choice

    Parameters:

        events_df: Dataframe of pyControl event/state entry times with one row per event/state entry.

        trials_df: Dataframe with one row per trial.

        trial_events: dict mapping the name of the trial event to the corresponding pyControl events
            or state entries.  The format of the trial_events argument is:

                trial_events = {trial_event: pyControl_event/events}

            For example the trial events argument for a reversal learning task might be:

                trial_events = {'initiation' : 'choice_state',
                                'choice'     : ('reward_left', 'reward_right', 'no_reward')}

            This specifies that two times should be recorded in each row of the trials_df dataframe,
            one called 'initiation' whose time is given by entry into the tasks 'choice_state' and
            annother called 'choice', whose time is given by entry into any one of the tasks
            'reward_left','reward_right' or 'no_reward' states. Each trial event must occur once and
            only once on each trial. For this reason pyControl state entries rather than events
            triggered by subject's behavioural responses are usually used.  If you need to record
            times of subject's actions that do not trigger state transitions, use the trial_responses
            argument.

        trial_responses: dict specifying subjects responses whose times should be recorded in trials_df.
            A response is defined as the first occurence of a given pyControl event following a specified
            trial_event. The format of the trial_responses argument is:

                trial_responses = {trial_response: {preceding_trial_event: pyControl_event/events}}

            For example on a Pavlovian conditioning task if we want to record the time of the subjects
            first magazine entry following stimulus onset, we could specify:

                trial_responses = {'response': {'stimulus_onset': 'magazine_entry'}}

            This specifies that we want to record the time of the first pyControl 'magazine_entry' event
            after each 'stimulus_onset' trial event (specified using the trial_events argument) and
            record it in trials_df as column trials_df.times.response.

    Returns:
        trials_df : Dataframe with one row per trial with trial event times added as new columns.
    """
    # Convert single event names to lists.
    trial_events = {k: [v] if isinstance(v, str) else v for k, v in trial_events.items()}
    # Find trial event times.
    trial_times = {k: events_df.loc[events_df.name.isin(v), "time"].values for k, v in trial_events.items()}
    trial_times_df = pd.DataFrame({k: pd.Series(v) for k, v in trial_times.items()})[: len(trials_df)]
    # Find trial response times.
    if trial_responses:
        for trial_response, spec_dict in trial_responses.items():
            trial_event, pycontrol_events = next(iter(spec_dict.items()))
            pycontrol_events = [pycontrol_events] if isinstance(pycontrol_events, str) else pycontrol_events
            pyc_event_times = events_df.loc[events_df.name.isin(pycontrol_events), "time"].to_numpy()
            response_inds = np.searchsorted(pyc_event_times, trial_times[trial_event])
            response_times = pyc_event_times[response_inds[response_inds < len(pyc_event_times)]]
            trial_times_df[trial_response] = pd.Series(response_times)
    # Convert trial_df columns to MultiIndex and add times columns.
    trial_times_df.columns = pd.MultiIndex.from_product([["times"], trial_times_df.columns])
    trials_df.columns = pd.MultiIndex.from_product([trials_df.columns, [""]])
    trials_df = pd.concat(
        [trials_df, trial_times_df],
        axis=1,
    )
    return trials_df
