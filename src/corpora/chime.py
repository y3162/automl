import logging
import re
from pathlib import Path

from .audio import HEADER, Parser, audio_paths, recordings


_ENVIRONMENTS = {"BUS", "CAF", "PED", "STR"}
_MICROPHONES = frozenset("123456")
_EMBEDDED_NAME = re.compile(r"([FM][0-9]{2})_([0-9]{6}_[0-9]{3})_([A-Z0-9]+)")


def chime_rows(root, readers):
    directory = Path("data/audio/16kHz")

    def attributes(path):
        track, *folders, _ = path.relative_to(directory).parts
        condition = folders[0] if folders else None
        split, scene, recording = (None, None, None)
        if condition:
            labels = condition.split("_")
            split = labels[0]
            if len(labels) == 3:
                scene, recording = labels[1:]
        stem, _, mic = path.stem.partition(".CH")
        if track == "embedded":
            match = _EMBEDDED_NAME.fullmatch(stem)
            environment = speaker = session = None
            if not match:
                logging.getLogger(__name__).warning("Malformed CHiME embedded recording name: %s", path)
            else:
                speaker, session, code = match.groups()
                if code in _ENVIRONMENTS:
                    environment = code.lower()
                else:
                    logging.getLogger(__name__).warning("Unknown CHiME embedded environment %s: %s", code, path)
            if mic != "0" and mic not in _MICROPHONES:
                logging.getLogger(__name__).warning("Invalid CHiME embedded mic_channel: %s", path)
                mic = environment = None
            return track, None, None, environment, None, speaker, session, mic
        if track == "backgrounds":
            match = re.fullmatch(r"BGD_(\d{6}_\d{3})_([A-Za-z0-9]+)", stem)
            environment = None
            session = match[1] if match else None
            if not match:
                logging.getLogger(__name__).warning("Unknown CHiME background utterance_id and environment: %s", path)
            elif match[2] in _ENVIRONMENTS:
                environment = match[2].lower()
            else:
                logging.getLogger(__name__).warning("Unknown CHiME background environment: %s", path)
            if mic not in _MICROPHONES:
                logging.getLogger(__name__).warning("Unknown CHiME background mic_channel: %s", path)
                mic = None
            return track, condition, split, environment, recording, None, session, mic
        tokens = stem.split("_")
        speaker = utterance = None
        if len(tokens) >= 2 and all(token.isalnum() for token in tokens):
            speaker = tokens[0]
            utterance = "_".join(tokens[1:-1]) if len(tokens) > 2 else tokens[1]
        else:
            logging.getLogger(__name__).warning("Unknown CHiME speaker_label and utterance_id: %s", path)
        if mic and mic != "0" and mic not in _MICROPHONES:
            logging.getLogger(__name__).warning("Unknown CHiME microphone: %s", path)
            mic = None
        return (
            track,
            condition,
            split,
            scene,
            recording,
            speaker,
            utterance,
            mic or None,
        )

    return recordings(root, audio_paths(root / directory), readers, attributes)


parser = Parser(
    HEADER
    | dict.fromkeys(
        (
            "track",
            "condition",
            "official_split",
            "environment",
            "recording_type",
            "speaker_label",
            "utterance_id",
            "mic_channel",
        ),
        "VARCHAR",
    ),
    chime_rows,
)
