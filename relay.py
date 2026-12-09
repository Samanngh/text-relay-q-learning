"""An original text task about preparing and transmitting a relay signal."""

from dataclasses import dataclass
from itertools import product
import random
import re

import numpy as np


COMMANDS = (
    "inspect relay", "set amber mode", "set cobalt mode",
    "send via north", "send via south", "clear display", "check battery",
)
MODES = ("amber", "cobalt")
CHANNELS = ("north", "south")
PHASES = ("inspection", "configuration", "transmission")
TRAIN_TEMPLATES = (
    "Stage: {phase}. Requested mode: {mode}. Channel: {channel}.",
    "Relay log lists {phase} with mode {mode} and channel {channel}.",
)
TEST_TEMPLATES = (
    "The operator requests {mode} on {channel}. Work remaining: {phase}.",
    "Next comes {phase}. Route the signal to {channel} using {mode}.",
)
STEP_LIMIT = 8


@dataclass(frozen=True)
class Transition:
    observation: str
    reward: float
    done: bool
    succeeded: bool


class Relay:
    """The agent sees text and chooses a command from a shared action set."""

    def __init__(self, seed, templates=TRAIN_TEMPLATES):
        self.rng = random.Random(seed)
        self.templates = templates
        self.done = True

    def reset(self):
        self.mode = self.rng.choice(MODES)
        self.channel = self.rng.choice(CHANNELS)
        self.template = self.rng.choice(self.templates)
        self.phase = self.steps = 0
        self.done = False
        return self.observation()

    def observation(self):
        return self.template.format(phase=PHASES[self.phase], mode=self.mode, channel=self.channel)

    def step(self, action):
        if self.done:
            raise ValueError("Reset the relay before starting another episode")
        if not 0 <= action < len(COMMANDS):
            raise ValueError("Command index is out of range")
        expected = ("inspect relay", f"set {self.mode} mode", f"send via {self.channel}")
        correct = COMMANDS[action] == expected[self.phase]
        succeeded = correct and self.phase == len(PHASES) - 1
        if correct and not succeeded:
            self.phase += 1
        self.steps += 1
        self.done = succeeded or self.steps == STEP_LIMIT
        reward = 1.0 if succeeded else (-0.02 if correct else -0.10)
        return Transition(self.observation(), reward, self.done, succeeded)


def words(observation):
    return re.findall(r"[a-z]+", observation.lower())


class BagOfWords:
    """Encode known words using a vocabulary built from the training templates."""

    def __init__(self):
        tokens = set()
        for template, phase, mode, channel in product(TRAIN_TEMPLATES, PHASES, MODES, CHANNELS):
            tokens.update(words(template.format(phase=phase, mode=mode, channel=channel)))
        self.indices = {word: index for index, word in enumerate(sorted(tokens))}

    def __len__(self):
        return len(self.indices)

    def __call__(self, observation):
        vector = np.zeros(len(self), dtype=np.float32)
        for word in set(words(observation)) & self.indices.keys():
            vector[self.indices[word]] = 1.0
        return vector / max(1.0, np.linalg.norm(vector))
