"""Physically-motivated synthetic 3-axis vibration simulator (SIMULATED INPUT).

Purpose: exercise the complete pipeline before real fan data exists. It is NOT a
validated model of our fan. A model trained on these signals must be retrained
on recorded ADXL345 data before it is trusted on hardware.

The simulator is *stateful and phase-continuous*: ``generate(n)`` can be called
repeatedly (the dashboard streams 0.25-0.5 s chunks) and conditions can be
switched at any time. Switching changes the generated SIGNAL only; the
classification is always computed by the ML pipeline from that signal.

Signal model per axis (all in g):
  gravity (session-specific tilt)
  + sum_k a_k(t) cos(k*phi(t) + theta)      shaft orders 1x..6x (radial axes in
                                             quadrature -> rotating force vector)
  + a_bpf cos(n_blades*phi)                  blade-pass tone
  + a_sub cos(0.5*phi)                       sub-harmonic (looseness)
  + resonance(white noise + impacts)         structural resonance, 2nd-order IIR
  + hf_resonance(bearing impulses / rub)     reserved anomalies only
  + broadband mechanical noise + ambient tone
  + sensor noise, then quantised to 3.9 mg/LSB and clipped to +/-4 g
where phi(t) integrates a wandering shaft speed that spins up/down smoothly.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.signal import iirpeak, lfilter, lfilter_zi

KNOWN_CONDITIONS = ("OFF", "NORMAL", "IMBALANCE", "LOOSE_MOUNT")
ANOMALY_CONDITIONS = ("ANOMALY_BEARING", "ANOMALY_RUB")
ALL_CONDITIONS = KNOWN_CONDITIONS + ANOMALY_CONDITIONS

N_ORDERS = 6  # shaft harmonics 1x..6x
# Index layout of the ramped amplitude vector
_A_ORD = slice(0, N_ORDERS)
_I_BPF, _I_SUB, _I_BROAD, _I_RESN, _I_IMPACT, _I_DEFECT, _I_HFBURST, _I_RUB = range(
    N_ORDERS, N_ORDERS + 8
)
_N_AMPS = N_ORDERS + 8


def _logu(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


@dataclass
class MachineParams:
    """Session-level variation: fan unit, mounting, sensor placement."""

    f_rot_hz: float
    n_blades: int
    gravity: np.ndarray
    sensor_noise_g: np.ndarray
    radial_gain: np.ndarray  # (3,) transmissibility for radial (1x) forces
    bpf_gain: np.ndarray  # (3,) transmissibility for blade-pass forces
    order_phase: np.ndarray  # (3, N_ORDERS) random phase per axis/order
    bpf_phase: np.ndarray  # (3,)
    resonance_hz: float
    resonance_q: float
    hf_resonance_hz: float
    hf_resonance_q: float
    mech_noise_g: float
    resonance_noise_g: float
    speed_wander: float
    ambient_hz: float
    ambient_g: float


def sample_machine(rng: np.random.Generator) -> MachineParams:
    roll, pitch = np.deg2rad(rng.normal(0.0, 8.0, size=2))
    g = np.array(
        [np.sin(pitch), -np.sin(roll) * np.cos(pitch), np.cos(roll) * np.cos(pitch)]
    )
    return MachineParams(
        f_rot_hz=float(rng.uniform(20.0, 45.0)),
        n_blades=int(rng.choice([5, 7, 7, 9])),
        gravity=g,
        sensor_noise_g=rng.uniform(0.003, 0.006, size=3),
        radial_gain=np.array(
            [rng.uniform(0.6, 1.4), rng.uniform(0.6, 1.4), rng.uniform(0.15, 0.5)]
        ),
        bpf_gain=np.array(
            [rng.uniform(0.3, 0.9), rng.uniform(0.3, 0.9), rng.uniform(0.6, 1.4)]
        ),
        order_phase=rng.uniform(0, 2 * np.pi, size=(3, N_ORDERS)),
        bpf_phase=rng.uniform(0, 2 * np.pi, size=3),
        resonance_hz=float(rng.uniform(90.0, 220.0)),
        resonance_q=float(rng.uniform(4.0, 12.0)),
        hf_resonance_hz=float(rng.uniform(280.0, 370.0)),
        hf_resonance_q=float(rng.uniform(6.0, 15.0)),
        mech_noise_g=float(rng.uniform(0.001, 0.004)),
        resonance_noise_g=float(rng.uniform(0.002, 0.008)),
        speed_wander=float(rng.uniform(0.001, 0.005)),
        ambient_hz=float(rng.uniform(15.0, 120.0)),
        ambient_g=float(rng.uniform(0.0, 0.003)) if rng.random() < 0.4 else 0.0,
    )


@dataclass
class ConditionParams:
    name: str
    running: bool
    amps: np.ndarray = field(default_factory=lambda: np.zeros(_N_AMPS))
    speed_factor: float = 1.0
    impact_prob_per_rev: float = 0.0
    truncate_axis: int = -1
    truncate_level: float = 1.0  # fraction of 1x amplitude kept on one side
    defect_order: float = 0.0
    rub_duty: float = 0.0
    bump_rate_hz: float = 0.0  # random external bumps (OFF state realism)


def sample_condition(name: str, rng: np.random.Generator, severity: float = 1.0) -> ConditionParams:
    """Draw condition amplitudes. Ranges deliberately overlap between classes.

    ``severity`` (default 1.0 = the training/evaluation distribution) scales
    only the fault-specific components (dashboard demo control). It changes
    the generated signal; the pipeline still has to detect it.
    """
    if name not in ALL_CONDITIONS:
        raise ValueError(f"unknown condition {name!r}")
    a = np.zeros(_N_AMPS)
    c = ConditionParams(name=name, running=name != "OFF", amps=a)
    if name == "OFF":
        c.bump_rate_hz = float(rng.uniform(0.0, 0.4))
        a[_I_IMPACT] = _logu(rng, 0.005, 0.03)  # bump amplitude
        return c

    # Healthy baseline shared by NORMAL and the reserved anomalies
    a1 = _logu(rng, 0.006, 0.030)
    a[0] = a1
    a[1] = a1 * rng.uniform(0.05, 0.30)
    a[2] = a1 * rng.uniform(0.0, 0.15)
    a[_I_BPF] = _logu(rng, 0.005, 0.030)
    a[_I_BROAD] = 1.0
    a[_I_RESN] = 1.0
    c.speed_factor = float(rng.uniform(0.98, 1.02))

    if name == "IMBALANCE":
        a1 = _logu(rng, 0.022, 0.090)  # overlaps the NORMAL upper range
        a[0] = a1
        a[1] = a1 * rng.uniform(0.03, 0.20)
        a[2] = a1 * rng.uniform(0.0, 0.08)
        a[_I_BROAD] = rng.uniform(1.0, 1.3)
        c.speed_factor = float(rng.uniform(0.95, 1.0))
    elif name == "LOOSE_MOUNT":
        a1 = _logu(rng, 0.008, 0.045)
        a[0] = a1
        decay = rng.uniform(0.5, 0.85)
        first = rng.uniform(0.35, 0.9)
        for k in range(1, N_ORDERS):  # orders 2x..6x
            a[k] = a1 * first * decay ** (k - 1) * rng.uniform(0.7, 1.3)
        a[_I_SUB] = a1 * rng.uniform(0.05, 0.4) if rng.random() < 0.6 else 0.0
        a[_I_IMPACT] = _logu(rng, 0.02, 0.12)
        c.impact_prob_per_rev = float(rng.uniform(0.1, 0.6))
        c.truncate_axis = int(rng.integers(0, 2))
        c.truncate_level = float(rng.uniform(0.4, 0.8))
        a[_I_BROAD] = rng.uniform(1.1, 1.8)
        a[_I_RESN] = rng.uniform(1.0, 1.6)
    elif name == "ANOMALY_BEARING":
        q = rng.uniform(3.05, 5.4)
        while abs(q - round(q)) < 0.12:  # keep it non-synchronous
            q = rng.uniform(3.05, 5.4)
        c.defect_order = float(q)
        a[_I_DEFECT] = _logu(rng, 0.006, 0.03)
        a[_I_HFBURST] = _logu(rng, 0.02, 0.08)
    elif name == "ANOMALY_RUB":
        c.speed_factor = float(rng.uniform(0.82, 0.92))
        a[0] *= rng.uniform(1.0, 1.5)
        a[_I_RUB] = _logu(rng, 0.02, 0.07)
        c.rub_duty = float(rng.uniform(0.1, 0.3))
    if severity != 1.0:
        if name == "IMBALANCE":
            a[0] *= severity
        elif name == "LOOSE_MOUNT":
            a[1:N_ORDERS] *= severity
            a[_I_SUB] *= severity
            a[_I_IMPACT] *= severity
        elif name in ANOMALY_CONDITIONS:
            a[[_I_DEFECT, _I_HFBURST, _I_RUB]] *= severity
    return c


class VibrationSimulator:
    """Phase-continuous streaming generator of quantised 3-axis acceleration."""

    SPEED_TAU_S = 1.0  # spin-up / spin-down time constant
    AMP_TAU_S = 0.3  # condition transition time constant

    def __init__(
        self,
        sample_rate_hz: float = 800.0,
        lsb_g: float = 0.0039,
        max_counts: int = 1023,
        seed: int | np.random.SeedSequence | None = None,
        condition: str = "NORMAL",
        machine: MachineParams | None = None,
    ) -> None:
        self.fs = float(sample_rate_hz)
        self.lsb_g = lsb_g
        self.max_counts = max_counts
        self.rng = np.random.default_rng(seed)
        self.machine = machine or sample_machine(self.rng)
        self._init_filters()
        self.phase = float(self.rng.uniform(0, 2 * np.pi))
        self.ambient_phase = float(self.rng.uniform(0, 2 * np.pi))
        self.samples_generated = 0
        self.cond = sample_condition(condition, self.rng)
        self.speed = self.cond.speed_factor if self.cond.running else 0.0
        self.amps = self.cond.amps.copy()

    # ----------------------------------------------------------------- setup
    def _init_filters(self) -> None:
        m = self.machine
        nyq = self.fs / 2
        self._res_b, self._res_a = iirpeak(min(m.resonance_hz, 0.95 * nyq), m.resonance_q, fs=self.fs)
        self._hf_b, self._hf_a = iirpeak(min(m.hf_resonance_hz, 0.95 * nyq), m.hf_resonance_q, fs=self.fs)
        zr = lfilter_zi(self._res_b, self._res_a) * 0.0
        zh = lfilter_zi(self._hf_b, self._hf_a) * 0.0
        self._res_zi = np.tile(zr, (3, 1))
        self._hf_zi = np.tile(zh, (3, 1))
        imp = np.zeros(int(self.fs))
        imp[0] = 1.0
        self._res_imp_gain = 1.0 / np.max(np.abs(lfilter(self._res_b, self._res_a, imp)))
        self._hf_imp_gain = 1.0 / np.max(np.abs(lfilter(self._hf_b, self._hf_a, imp)))
        # noise through a peak filter loses power; normalise to unit output std
        noise = np.random.default_rng(0).standard_normal(8192)
        self._res_noise_gain = 1.0 / np.std(lfilter(self._res_b, self._res_a, noise))
        self._hf_noise_gain = 1.0 / np.std(lfilter(self._hf_b, self._hf_a, noise))
        self._wander_alpha = 1.0 / (0.5 * self.fs)
        self._wander_zi = np.zeros(1)

    # --------------------------------------------------------------- control
    @property
    def condition(self) -> str:
        return self.cond.name

    def set_condition(self, name: str, immediate: bool = False, severity: float = 1.0) -> None:
        self.cond = sample_condition(name, self.rng, severity)
        if immediate:
            self.amps = self.cond.amps.copy()
            self.speed = self.cond.speed_factor if self.cond.running else 0.0

    def new_machine(self) -> None:
        """Simulate a different fan / re-mounted sensor (new session)."""
        self.machine = sample_machine(self.rng)
        self._init_filters()

    # ------------------------------------------------------------- generate
    def _ramp(self, cur: np.ndarray | float, target, n: int, tau_s: float):
        k = np.exp(-np.arange(1, n + 1) / (tau_s * self.fs))
        cur = np.asarray(cur, dtype=float)
        target = np.asarray(target, dtype=float)
        return target[..., None] + (cur - target)[..., None] * k  # (..., n)

    def generate(self, n: int) -> np.ndarray:
        """Return (n, 3) acceleration in g (quantised + clipped like the ADXL345)."""
        n = int(n)
        if n <= 0:
            return np.zeros((0, 3))
        m, c, rng, fs = self.machine, self.cond, self.rng, self.fs

        speed_target = c.speed_factor if c.running else 0.0
        speed = self._ramp(self.speed, speed_target, n, self.SPEED_TAU_S)
        self.speed = float(speed[-1])
        amps = self._ramp(self.amps, c.amps, n, self.AMP_TAU_S)  # (A, n)
        self.amps = amps[:, -1].copy()

        # shaft speed with slow wander -> continuous phase
        wn = rng.standard_normal(n)
        wander, self._wander_zi = lfilter(
            [self._wander_alpha], [1.0, -(1.0 - self._wander_alpha)], wn, zi=self._wander_zi
        )
        wander *= np.sqrt((2 - self._wander_alpha) / self._wander_alpha) * m.speed_wander
        f_inst = m.f_rot_hz * speed * (1.0 + wander)
        phi = self.phase + np.cumsum(2 * np.pi * f_inst / fs)
        phi_prev = np.concatenate([[self.phase], phi[:-1]])
        self.phase = float(phi[-1])
        env = speed**2  # centrifugal / aerodynamic forces ~ omega^2
        running_env = np.clip(speed, 0.0, 1.0)

        out = np.zeros((3, n))
        # shaft orders: radial axes in quadrature (rotating force vector)
        for k in range(N_ORDERS):
            ak = amps[k] * env
            if not np.any(ak):
                continue
            arg = (k + 1) * phi
            out[0] += m.radial_gain[0] * ak * np.cos(arg + m.order_phase[0, k])
            out[1] += m.radial_gain[1] * ak * np.sin(arg + m.order_phase[0, k] + 0.3 * (m.order_phase[1, k] - np.pi))
            out[2] += m.radial_gain[2] * ak * np.cos(arg + m.order_phase[2, k])
        bpf = amps[_I_BPF] * env
        for ax in range(3):
            out[ax] += m.bpf_gain[ax] * bpf * np.cos(m.n_blades * phi + m.bpf_phase[ax])
        sub = amps[_I_SUB] * env
        if np.any(sub):
            for ax in range(2):
                out[ax] += m.radial_gain[ax] * sub * np.cos(0.5 * phi + m.order_phase[ax, 0])

        # looseness: one-sided truncation of a radial axis (rattle against stop)
        if c.truncate_axis >= 0 and np.any(amps[0]):
            lim = c.truncate_level * m.radial_gain[c.truncate_axis] * amps[0] * env
            ax = c.truncate_axis
            out[ax] = np.minimum(out[ax], lim)

        # structural resonance driven by noise + impacts
        res_in = rng.standard_normal((3, n)) * (m.resonance_noise_g * self._res_noise_gain) * (
            amps[_I_RESN] * running_env
        )
        rev_cross = np.floor(phi / (2 * np.pi)) > np.floor(phi_prev / (2 * np.pi))
        if c.running and c.impact_prob_per_rev > 0:
            hits = rev_cross & (rng.random(n) < c.impact_prob_per_rev)
            idx = np.flatnonzero(hits)
            if idx.size:
                mag = amps[_I_IMPACT, idx] * env[idx] * rng.uniform(0.5, 1.5, idx.size)
                sgn = rng.choice([-1.0, 1.0], size=idx.size)
                for ax in range(3):
                    res_in[ax, idx] += self._res_imp_gain * mag * sgn * m.radial_gain[ax] * rng.uniform(0.6, 1.0)
        if not c.running and c.bump_rate_hz > 0:
            hits = rng.random(n) < c.bump_rate_hz / fs
            idx = np.flatnonzero(hits)
            if idx.size:
                mag = amps[_I_IMPACT, idx] * rng.uniform(0.5, 1.5, idx.size)
                for ax in range(3):
                    res_in[ax, idx] += self._res_imp_gain * mag * rng.uniform(-1, 1, idx.size)
        for ax in range(3):
            y, self._res_zi[ax] = lfilter(self._res_b, self._res_a, res_in[ax], zi=self._res_zi[ax])
            out[ax] += y

        # reserved anomalies -> high-frequency resonance excitation
        hf_in = np.zeros((3, n))
        if c.defect_order > 0:
            dphi = c.defect_order * phi
            dphi_prev = c.defect_order * phi_prev
            tone = amps[_I_DEFECT] * env * (1.0 + 0.6 * np.cos(phi)) * np.cos(dphi)
            for ax in range(3):
                out[ax] += tone * (0.8 + 0.4 * ax / 2)
            cross = np.floor(dphi / (2 * np.pi)) > np.floor(dphi_prev / (2 * np.pi))
            idx = np.flatnonzero(cross)
            if idx.size:
                mag = amps[_I_HFBURST, idx] * env[idx] * (1.0 + 0.6 * np.cos(phi[idx]))
                for ax in range(3):
                    hf_in[ax, idx] += self._hf_imp_gain * mag * rng.uniform(0.6, 1.0)
        if c.rub_duty > 0:
            frac = np.mod(phi, 2 * np.pi) / (2 * np.pi)
            gate = (frac < c.rub_duty).astype(float)
            for ax in range(3):
                hf_in[ax] += gate * amps[_I_RUB] * env * self._hf_noise_gain * rng.standard_normal(n)
        if np.any(hf_in):
            for ax in range(3):
                y, self._hf_zi[ax] = lfilter(self._hf_b, self._hf_a, hf_in[ax], zi=self._hf_zi[ax])
                out[ax] += y
        else:  # keep filter state decaying consistently
            for ax in range(3):
                _, self._hf_zi[ax] = lfilter(self._hf_b, self._hf_a, np.zeros(n), zi=self._hf_zi[ax])

        # broadband mechanical + ambient + sensor noise + gravity
        out += rng.standard_normal((3, n)) * m.mech_noise_g * amps[_I_BROAD] * running_env
        if m.ambient_g > 0:
            t_phase = self.ambient_phase + np.cumsum(np.full(n, 2 * np.pi * m.ambient_hz / fs))
            self.ambient_phase = float(t_phase[-1] % (2 * np.pi))
            out += m.ambient_g * np.cos(t_phase) * np.array([0.6, 0.6, 1.0])[:, None]
        out += rng.standard_normal((3, n)) * m.sensor_noise_g[:, None]
        out += m.gravity[:, None]

        self.samples_generated += n
        counts = np.clip(np.rint(out.T / self.lsb_g), -self.max_counts - 1, self.max_counts)
        return counts * self.lsb_g


def generate_session(
    condition: str,
    duration_s: float,
    sample_rate_hz: float,
    seed: int | np.random.SeedSequence,
    lsb_g: float = 0.0039,
    max_counts: int = 1023,
) -> tuple[np.ndarray, MachineParams, ConditionParams]:
    """Steady-state recording of one independent session (new machine draw)."""
    sim = VibrationSimulator(sample_rate_hz, lsb_g, max_counts, seed=seed, condition=condition)
    n = int(round(duration_s * sample_rate_hz))
    # generate in chunks like a live stream (exercises state continuity)
    chunks, done = [], 0
    while done < n:
        k = min(4000, n - done)
        chunks.append(sim.generate(k))
        done += k
    return np.concatenate(chunks, axis=0), sim.machine, replace(sim.cond)
