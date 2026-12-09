# Adapted from VLN-CE vlnce_baselines/config/default.py (MIT License, Copyright
# (c) 2020 Jacob Krantz et al.); see THIRD_PARTY_NOTICES.md. LoopVLN keeps the
# experiment entries it uses, adds the FMM controller's map and resolves relative
# config paths against the repository root.
from pathlib import Path
from typing import List, Optional, Union

import habitat_baselines.config.default
from habitat.config.default import CONFIG_FILE_SEPARATOR
from habitat.config.default import Config as CN

from loopvln.simulation.extensions.config.default import (
    get_extended_config as get_task_config,
)

# -----------------------------------------------------------------------------
# EXPERIMENT CONFIG
# -----------------------------------------------------------------------------
_C = CN()
_C.BASE_TASK_CONFIG_PATH = "loopvln/simulation/extensions/config/r2r.yaml"
_C.TASK_CONFIG = CN()  # task_config will be stored as a config node
_C.ENV_NAME = "LoopVLNEnv"
_C.SIMULATOR_GPU_IDS = [0]
# -----------------------------------------------------------------------------
# OCCUPANCY MAP OF THE LOCAL FMM CONTROLLER
# -----------------------------------------------------------------------------
_C.MAP = CN()
_C.MAP.MAP_RESOLUTION = 5  # cm per cell
_C.MAP.MAP_SIZE_CM = 2400

def purge_keys(config: CN, keys: List[str]) -> None:
    for k in keys:
        del config[k]
        config.register_deprecated_key(k)


def get_config(
    config_paths: Optional[Union[List[str], str]] = None,
    opts: Optional[list] = None,
) -> CN:
    r"""Create a unified config with default values. Initialized from the
    habitat_baselines default config. Overwritten by values from
    `config_paths` and overwritten by options from `opts`.
    Args:
        config_paths: List of config paths or string that contains comma
        separated list of config paths.
        opts: Config options (keys, values) in a list (e.g., passed from
        command line into the config. For example, `opts = ['FOO.BAR',
        0.5]`. Argument can be used for parameter sweeping or quick tests.
    """
    config = CN()
    config.merge_from_other_cfg(habitat_baselines.config.default._C)
    purge_keys(config, ["SIMULATOR_GPU_ID", "TEST_EPISODE_COUNT"])
    config.merge_from_other_cfg(_C.clone())

    if config_paths:
        if isinstance(config_paths, str):
            if CONFIG_FILE_SEPARATOR in config_paths:
                config_paths = config_paths.split(CONFIG_FILE_SEPARATOR)
            else:
                config_paths = [config_paths]

        prev_task_config = ""
        for config_path in config_paths:
            config.merge_from_file(str(_config_path(config_path)))
            if config.BASE_TASK_CONFIG_PATH != prev_task_config:
                config.TASK_CONFIG = get_task_config(
                    str(_config_path(config.BASE_TASK_CONFIG_PATH))
                )
                prev_task_config = config.BASE_TASK_CONFIG_PATH

    if opts:
        config.CMD_TRAILING_OPTS = opts
        config.merge_from_list(opts)

    config.freeze()
    return config


def _config_path(path):
    path = Path(path)
    if path.is_absolute() or path.is_file():
        return path
    return Path(__file__).resolve().parents[3] / path
