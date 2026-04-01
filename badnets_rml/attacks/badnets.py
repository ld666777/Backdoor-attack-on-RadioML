from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .base import BaseBackdoorAttack


class BadNetsPatchAttack(BaseBackdoorAttack):
    """
    Radio/IQ version of BadNets.
    A local trigger is injected into a short temporal window of the I/Q sequence.

    Two modes are implemented:
    1) constant: replace/add a short constant patch on I and Q.
    2) sine: inject a short sinusoidal micro-pattern, usually stealthier on signals.
    """

    name = "badnets"

    def __init__(
        self,
        target_label: int,
        poison_rate: float = 0.1,
        source_label: Optional[int] = None,
        seed: int = 42,
        position: int = 96,
        length: int = 16,
        alpha: float = 0.9,
        mode: str = "constant",
        amp_i: float = 2.5,
        amp_q: float = -2.5,
        freq: float = 3.0,
        relative_to_std: bool = True,
        additive: bool = False,
    ):
        super().__init__(target_label=target_label, poison_rate=poison_rate, source_label=source_label, seed=seed)
        self.position = int(position)
        self.length = int(length)
        self.alpha = float(alpha)
        self.mode = mode
        self.amp_i = float(amp_i)
        self.amp_q = float(amp_q)
        self.freq = float(freq)
        self.relative_to_std = bool(relative_to_std)
        self.additive = bool(additive)

    def _trigger_template(self) -> np.ndarray:
        if self.mode == "constant":
            trig = np.stack(
                [np.full(self.length, self.amp_i, dtype=np.float32), np.full(self.length, self.amp_q, dtype=np.float32)],
                axis=0,
            )
        elif self.mode == "sine":
            t = np.linspace(0, 2 * np.pi, self.length, endpoint=False, dtype=np.float32)
            trig = np.stack(
                [self.amp_i * np.sin(self.freq * t), self.amp_q * np.cos(self.freq * t)],
                axis=0,
            ).astype(np.float32)
        else:
            raise ValueError(f"Unknown trigger mode: {self.mode}")
        return trig.astype(np.float32)

    def apply_trigger(self, sample: np.ndarray) -> np.ndarray:
        out = np.array(sample, copy=True).astype(np.float32)
        _, signal_len = out.shape
        pos = min(max(self.position, 0), max(signal_len - 1, 0))
        end = min(pos + self.length, signal_len)
        seg_len = end - pos
        if seg_len <= 0:
            return out

        trigger = self._trigger_template()[:, :seg_len]
        scale = np.std(out) + 1e-6 if self.relative_to_std else 1.0
        trigger = trigger * scale

        if self.additive:
            out[:, pos:end] = out[:, pos:end] + self.alpha * trigger
        else:
            out[:, pos:end] = (1 - self.alpha) * out[:, pos:end] + self.alpha * trigger
        return out.astype(np.float32)

    def to_config(self) -> Dict:
        cfg = super().to_config()
        cfg.update(
            {
                "position": self.position,
                "length": self.length,
                "alpha": self.alpha,
                "mode": self.mode,
                "amp_i": self.amp_i,
                "amp_q": self.amp_q,
                "freq": self.freq,
                "relative_to_std": self.relative_to_std,
                "additive": self.additive,
            }
        )
        return cfg


class SineToneAttack(BaseBackdoorAttack):
    """
    Example of an extensible second attack:
    inject a low-energy sinusoid over the whole signal.

    This is not the original BadNets patch, but demonstrates how to add
    new trigger families without changing the training pipeline.
    """

    name = "sine_tone"

    def __init__(
        self,
        target_label: int,
        poison_rate: float = 0.1,
        source_label: Optional[int] = None,
        seed: int = 42,
        amplitude: float = 0.3,
        freq_cycles: float = 6.0,
        phase: float = 0.0,
        relative_to_std: bool = True,
    ):
        super().__init__(target_label=target_label, poison_rate=poison_rate, source_label=source_label, seed=seed)
        self.amplitude = float(amplitude)
        self.freq_cycles = float(freq_cycles)
        self.phase = float(phase)
        self.relative_to_std = bool(relative_to_std)

    def apply_trigger(self, sample: np.ndarray) -> np.ndarray:
        out = np.array(sample, copy=True).astype(np.float32)
        length = out.shape[1]
        t = np.linspace(0, 2 * np.pi, length, endpoint=False, dtype=np.float32)
        scale = np.std(out) + 1e-6 if self.relative_to_std else 1.0
        tone_i = self.amplitude * scale * np.sin(self.freq_cycles * t + self.phase)
        tone_q = self.amplitude * scale * np.cos(self.freq_cycles * t + self.phase)
        out[0] += tone_i.astype(np.float32)
        out[1] += tone_q.astype(np.float32)
        return out.astype(np.float32)

    def to_config(self) -> Dict:
        cfg = super().to_config()
        cfg.update(
            {
                "amplitude": self.amplitude,
                "freq_cycles": self.freq_cycles,
                "phase": self.phase,
                "relative_to_std": self.relative_to_std,
            }
        )
        return cfg


ATTACK_REGISTRY = {
    "badnets": BadNetsPatchAttack,
    "sine_tone": SineToneAttack,
    "none": None,
}



def build_attack(name: str, **kwargs):
    if name == "none":
        return None
    if name not in ATTACK_REGISTRY:
        raise ValueError(f"Unknown attack: {name}. Choices: {list(ATTACK_REGISTRY)}")
    cls = ATTACK_REGISTRY[name]
    import inspect
    sig = inspect.signature(cls.__init__)
    allowed = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return cls(**allowed)
