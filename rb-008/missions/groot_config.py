"""GR00T N1.7 loads this file with --modality-config-path."""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["front"]),
    "language": ModalityConfig(
        delta_indices=[0], modality_keys=["annotation.human.task_description"]
    ),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["arms"]),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=["arms"],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            )
        ],
    ),
}
register_modality_config(config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
