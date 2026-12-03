"""A microduck body in MuJoCo, served to the real `robotd` over TCP.

    uv run duck-body                      # one duck, a viewer
    uv run duck-body --ducks 4            # four, sharing one world and one window
    uv run duck-body --port 7801
    uv run duck-body --headless           # no window, for tests and for many ducks

Then, on the daemon side:

    robotd --sim 127.0.0.1:7801

One duck per TCP port, from `--port` upwards, and one `mj_step` for all of them — so ducks share
a floor and can bump into each other, which is the difference between a room with four robots in
it and four robots on the same screen.

Everything above `duck_control::io::RobotIo` is the code that runs on a real robot — the 50 Hz loop,
the ONNX policies, safety, fall detection, odometry, kinematics, every IPC call. This process is the
only part that knows there is no robot.

**Why this repo.** It already owns the scenes, the BAM actuator models fitted to the real XL330s and
mjlab; serving a body to a daemon is the mirror of the sim2real it does today. The daemon-side half
lives in `microduck` because it implements an in-repo trait against an in-repo protocol.

## The protocol

Newline-delimited JSON over TCP, one request and one answer per line, `protocol` checked in the
handshake — the two halves live in two repositories, so "your simulator is old" and "your daemon is
old" must not be the same symptom. `duck_control::sim` is the other end and carries the reasoning
for TCP-not-a-unix-socket and JSON-not-a-packed-struct.

## Two mappings this side owns, on purpose

**Fifteen joints out here, fourteen in the model.** The daemon indexes joints as `JOINT_NAMES`,
which includes `mouth` at index 9; no alpha policy drives it and the walking model does not have it.
The daemon must not learn that, so this inserts and drops it. Where the knowledge about a model's
own shape lives is the whole reason the protocol carries the robot's units rather than MuJoCo's.

**Gravity, not just orientation.** The policy observes projected gravity in the trunk frame. MuJoCo
gives an orientation quaternion, so this does the rotation — the same arithmetic the IMU's SFLP
filter does on the robot, on the other side of the same wire.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import socket
import socketserver
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from mjlab_microduck.sim.camera import FPS as CAMERA_FPS
from mjlab_microduck.sim.camera import Camera, FrameHandler, FrameServer
from mjlab_microduck.sim.tof import COLS, ROWS, Tof

PROTOCOL = 1

# What the policies were trained at, and what `scripts/infer_policy.py` sets. The scenes ship 0.002;
# with that script's decimation of 4 this is exactly the 50 Hz the daemon's control loop runs at.
# Not a performance knob: the BAM actuator fit, the contact solref and the joint armature are all
# tuned at this step, so 0.002 gives a duck whose legs reach the right angles and still cannot hold
# itself up.
TIMESTEP = 0.005

# Where `scripts/infer_policy.py` puts a duck before it starts: trunk this high, upright, every joint
# at the home pose. Not a keyframe — the keyframes are poses and this is a *placement*.
HOME_TRUNK_Z = 0.125

# `duck_ipc_proto::JOINT_NAMES`, which is protocol: every positional array on the wire is indexed by
# it. Duplicated here rather than shared, because the two repositories cannot share a constant — and
# checked against the model at startup, which is the next best thing.
JOINT_NAMES = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
MOUTH_INDEX = JOINT_NAMES.index("mouth")

# `duck_control::DEFAULT_POSITION`, and `DEFAULT_POSE` in `infer_policy.py` with the mouth put back.
# The right leg is mirrored, not symmetric — worth reading rather than assuming.
HOME_POSE = (
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
)

SCENES = Path(__file__).resolve().parents[1] / "robot" / "microduck"
INFER_POLICY = Path(__file__).resolve().parents[3] / "scripts" / "infer_policy.py"

# **The actuator the policies were trained against, by default.** BAM's XL330 model behind the same
# 3-6 physics-step command delay as training. The XML's own position actuators are a different
# servo, so a policy run on them is not quite the one that was trained: velstand barely notices,
# roller.onnx overshoots its commanded speed.
# What BAM needs is borrowed from `scripts/infer_policy.py`, whose constants are test-locked to the
# training cfg (`tests/test_infer_policy_bam.py`), rather than copied a second time.
# Battery and sag at the values `infer_policy.py` runs at; training samples both per env.
BAM_VIN = 7.4
BAM_VIN_DROP_GAIN = 0.1

# Bearing drag on the passive wheels: the last stage of `wheel_friction_curriculum`, which the roller
# policies finish training at. The XML keeps 0 because drag breaks training from scratch; with 0 here
# a roller duck never slows down once it is moving.
WHEEL_FRICTIONLOSS = 0.0015
# `scene.xml`, not `scene_walk.xml`: the walking scene includes the model the RL work trains
# against, whose actuator default classes carry `contype="0" conaffinity="0"`, so the robot collides
# with nothing and sinks through a floor the scene really does contain.
DEFAULT_SCENE = SCENES / "scene.xml"
# The robot with no floor and no scenery — what extra ducks are attached from.
ROBOT_ONLY = SCENES / "robot_allcollisions.xml"

# Far enough apart not to touch at rest, close enough to be in one screenful.
SPACING = 0.5

# What the robot reports and nothing here simulates. Constants rather than omissions, so
# `robotctl health` shows a plausible robot instead of an alarming one.
NOMINAL_VOLTS = 7.4
NOMINAL_TEMP_C = 32.0


def duck_prefix(index: int) -> str:
    """`""` for the first duck — it is the scene's own — and `d1_`, `d2_` … for attached ones."""
    return "" if index == 0 else f"d{index}_"


def load_infer_policy():
    spec = importlib.util.spec_from_file_location("infer_policy", INFER_POLICY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Bam:
    """How every duck in the world is actuated when it is BAM: the motors and their delay."""

    def __init__(self, per_joint_motors):
        self.ip = load_infer_policy()
        self.per_joint_motors = per_joint_motors

    def joint_models(self, joint_names):
        """`(carrier, models, motor names)` for these joints, prefix stripped."""
        from mjlab_microduck import bam_servos

        ip = self.ip
        base = [re.sub(r"^d\d+_", "", name) for name in joint_names]
        default = ip.load_bam_model(ip.BAM_KP_FW, BAM_VIN, ip.BAM_MAX_CURRENT)
        try:
            return bam_servos.resolve_joint_models(
                base, ip.BAM_MOTOR_NAME, ip.BAM_MODEL, self.per_joint_motors, default_model=default
            )
        except FileNotFoundError as error:
            raise SystemExit(
                f"{error}\nThe installed bam predates the metal-gear servo model: run `uv sync` in "
                "microduck_rl, or pass --plastic-gears."
            )

    def motorize(self, spec: mujoco.MjSpec) -> None:
        """What `infer_policy.load_mujoco_with_bam` does to a scene, for every duck in this one."""
        ip = self.ip
        targets = [a for a in spec.actuators if "passive_" not in self._target(a)]
        _, models, _ = self.joint_models([self._target(a) for a in targets])
        force_limit = max(BAM_VIN * m.kt.value / m.R.value for m in models)
        joints = {j.name: j for j in spec.joints}
        for act in targets:
            act.set_to_motor()
            act.forcelimited = True
            act.forcerange = (-force_limit, force_limit)
            act.ctrllimited = False
            act.gear = [1.0, 0, 0, 0, 0, 0]
            joint = joints[self._target(act)]
            joint.damping = np.zeros((3, 1))
            joint.frictionloss = 0.0
            joint.solref_friction = ip.BAM_STIFF_SOLREF_FRICTION
            joint.solimp_friction = ip.BAM_STIFF_SOLIMP_FRICTION

    @staticmethod
    def _target(act) -> str:
        return act.target.name if hasattr(act.target, "name") else str(act.target)


def build_world(scene: Path, count: int, bam: Bam | None = None) -> mujoco.MjModel:
    """One model holding `count` ducks, so they share a floor and can bump into each other.

    The scene already contains one duck; the rest are attached to it under a name prefix, which is
    what `MjSpec` is for. Sharing a world rather than running N simulators is the whole point: two
    ducks in separate physics can be beside each other on a screen and never touch, and "beside each
    other" is what every social behaviour is about.
    """
    if count == 1 and bam is None:
        return mujoco.MjModel.from_xml_path(str(scene))

    spec = mujoco.MjSpec.from_file(str(scene))
    for index in range(1, count):
        # A fresh child every time: `attach` renames the spec it is given, so reusing one gives the
        # third duck names like `d2_d1_left_hip_yaw` and a compile error about incompatible ids.
        robot = mujoco.MjSpec.from_file(str(ROBOT_ONLY))
        frame = spec.worldbody.add_frame(pos=[0.0, index * SPACING, 0.0])
        spec.attach(robot, prefix=duck_prefix(index), frame=frame)
    if bam is not None:
        bam.motorize(spec)
    return spec.compile()


def pose_table(scene: Path, keyframe: str) -> tuple[dict[str, float] | None, float]:
    """A named pose from the scene's keyframes, as joint name → angle.

    Read from a single-duck model and applied by name, because attaching a robot does not bring the
    scene's keyframes with it — and a pose is a fact about the robot, not about how many of them are
    in the room.
    """
    if keyframe.upper() == "HOME":
        return None, HOME_TRUNK_Z
    model = mujoco.MjModel.from_xml_path(str(scene))
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, i) for i in range(model.nkey)]
    if keyframe not in names:
        raise SystemExit(
            f"no keyframe {keyframe!r} in {scene.name}. It has: {', '.join(n for n in names if n)}"
        )
    qpos = model.key_qpos[names.index(keyframe)]
    table = {}
    for joint in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if name in JOINT_NAMES:
            table[name] = float(qpos[model.jnt_qposadr[joint]])
    # The keyframe's own trunk height, not the home one: a seated duck placed at standing height is
    # a duck hovering above the floor, which drops the moment anybody enables it.
    return table, float(qpos[2])


def gravity_in_trunk(quat: np.ndarray) -> np.ndarray:
    """World gravity in the trunk frame. Upright is `[0, 0, -1]`.

    What the policy actually observes, and it is here rather than in the daemon because the daemon's
    IMU delivers exactly this, already rotated, from the sensor's own filter.
    """
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, quat)
    return -rotation.reshape(3, 3).T[:, 2]


class World:
    """The physics, shared by every duck in it.

    One `mj_step` advances all of them, which is what makes a shove real rather than decorative. The
    lock is held only to copy numbers in or out, never across a step: a daemon asking for sensors
    must not wait on the solver, for the same reason a real bus read does not wait on a servo.
    """

    def __init__(self, scene: Path, count: int = 1, bam: Bam | None = None,
                 wheel_frictionloss: float = WHEEL_FRICTIONLOSS):
        self.bam = bam
        self.model = build_world(scene, count, bam)
        self.model.opt.timestep = TIMESTEP
        for j in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if re.search(r"passive_.*wheel", name):
                self.model.dof_frictionloss[self.model.jnt_dofadr[j]] = wheel_frictionloss
        self.data = mujoco.MjData(self.model)
        self.lock = threading.Lock()
        self.bodies: list[Body] = []
        self.record = None

    def record_to(self, path: Path, **header) -> None:
        """Write the whole world's `qpos` once per `step` batch, for replaying the run afterwards.

        **Recorded here, rendered elsewhere.** Drawing frames in this process costs exactly the
        real time the daemons need, so what is kept is only what a renderer needs to put every body
        back where it was: one JSON line per control tick with the wall clock, the sim time and
        `qpos`. The world's own `qpos`, not any daemon's view of it — the trunk's true place on the
        floor, and a ball's, are in nothing a daemon can read.

        **Line-buffered.** The simulator is stopped with SIGTERM, which no `finally` sees, so a
        line is on disk as soon as it is written.
        """
        self.record = open(path, "w", buffering=1)
        self.record.write(json.dumps({
            "header": True, "nq": int(self.model.nq), "timestep": float(self.model.opt.timestep),
            "wall0": time.time(), **header,
        }) + "\n")

    def step(self, times: int = 1) -> None:
        """Advance the world, taking the lock once for the whole batch.

        **Batched because the lock is the bottleneck, not the solver.** Four daemons at 50 Hz make
        400 requests a second, each of which wants this lock, and Python hands the GIL around
        between every one of them — so a physics loop taking and releasing it 200 times a second
        loses. Four steps at 5 ms is 20 ms of world, which is exactly one control tick, so nothing
        sees a sensor older than the tick it belongs to.
        """
        rec = self.record
        with self.lock:
            for _ in range(times):
                for body in self.bodies:
                    body.actuate()
                mujoco.mj_step(self.model, self.data)
                # A duck nobody has enabled yet is put back where it was. Physics is shared, so
                # it cannot simply not be stepped — and a hand steadying one robot while another
                # walks about is an ordinary thing for a room to contain.
                for body in self.bodies:
                    if not body.released:
                        body.restore()
                    elif self.data.time < body.steady_until:
                        body.steady()
            snapshot = (self.data.qpos.tolist(), float(self.data.time)) if rec else None
        # Written outside the lock: a daemon's read must not wait on a file.
        if snapshot is not None:
            qpos, now = snapshot
            try:
                # 1e-5 rad and 10 µm are far below anything a frame shows, and it halves the file.
                rec.write(json.dumps({
                    "w": round(time.time(), 4), "t": round(now, 4), "q": [round(v, 5) for v in qpos],
                }) + "\n")
            except OSError as e:
                # A full disk ends the recording, not the world the daemons are standing in.
                print(f"[body] recording stopped: {e}", flush=True)
                self.record = None
                try:
                    rec.close()
                except OSError:
                    pass


class Body:
    """One duck's view of the world: its joints, its actuators, its trunk."""

    def __init__(
        self, world: World, index: int, limp: bool = False, kp: float = 200.0, steady_s: float = 0.0
    ):
        self.world = world
        self.index = index
        self.prefix = duck_prefix(index)
        model = world.model

        def ident(kind, name):
            found = mujoco.mj_name2id(model, kind, self.prefix + name)
            if found < 0:
                raise SystemExit(f"the model has no {name!r} for duck {index}")
            return found

        # By name, never by index: an MJCF edit reorders silently.
        self.actuators = []
        self.to_wire = []
        for wire_index, name in enumerate(JOINT_NAMES):
            found = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.prefix + name)
            if found >= 0:
                self.actuators.append(found)
                self.to_wire.append(wire_index)
        if not self.actuators:
            raise SystemExit(f"no actuated joints for duck {index} (prefix {self.prefix!r})")

        self.qpos_adr = np.array(
            [model.jnt_qposadr[model.actuator_trnid[a, 0]] for a in self.actuators]
        )
        self.qvel_adr = np.array(
            [model.jnt_dofadr[model.actuator_trnid[a, 0]] for a in self.actuators]
        )
        # The depth sensor, on the model's own `tof` site — so a head that turns takes it along,
        # which is what makes `robot.look` a way to scan a room.
        self.tof = Tof(model, ident(mujoco.mjtObj.mjOBJ_SITE, "tof"), seed=index)
        # Built only when this duck is one of `--cameras`: a renderer costs 12 ms a frame, which is
        # forty times what stepping four ducks' physics costs.
        self.camera: Camera | None = None
        self.trunk_joint = ident(mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
        self.trunk = int(model.jnt_qposadr[self.trunk_joint])
        self.trunk_dof = int(model.jnt_dofadr[ident(mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")])

        self.actuator_slice = np.array(self.actuators)
        self._gain = model.actuator_gainprm[self.actuator_slice, 0].copy()

        # **Held until the daemon takes it.** A biped at a static pose is not stable: holding the
        # home pose with position control alone puts this duck on the ground in under a second, at
        # any timestep, from any placement — `infer_policy.py` never does it, because it has the
        # policy balancing from step zero. `robotd` deliberately does not enable torque when it
        # starts, so the seconds before it would be spent falling over.
        self.released = limp
        self.torque_on = not limp
        self.kp = kp
        self.held = None
        # **A hand on the trunk while `robotd` brings the joints up.** Torque on is followed by an
        # open-loop ramp to the home pose with no policy balancing, and on wheels nothing holds any
        # pose: from SIT, STAND or HOME, gains on, a roller duck is on its side inside a second. A
        # person holds a real one through that ramp; this holds the trunk's orientation and place
        # for `steady_s` of sim time after torque on, height left free so it settles onto its feet.
        # A stopgap for roller mode, which has no stand-up policy: a real duck gets up by itself.
        self.steady_s = steady_s
        self.steady_until = 0.0

        # One controller per duck: each has its own gain, its own battery sag and its own delay.
        self.bam = None
        if world.bam is not None:
            from bam.mujoco import MujocoController
            from mjlab_microduck import bam_servos

            ip = world.bam.ip
            names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in self.actuators]
            carrier, models, _ = world.bam.joint_models(names)
            carrier.actuator.kp = kp
            carrier.actuator.vin = BAM_VIN
            carrier.actuator.max_current = ip.BAM_MAX_CURRENT
            bam_servos.vectorize_parameters(carrier, models)
            self.bam = MujocoController(
                carrier, names, model, world.data,
                vin_drop_gain=BAM_VIN_DROP_GAIN, vin_min=ip.BAM_VIN_MIN,
            )
            self.delay = ip.BamCommandDelay(ip.BAM_DELAY_MIN_LAG, ip.BAM_DELAY_MAX_LAG, seed=index)

    # ── placement ─────────────────────────────────────────────────────────

    def place(self, pose: dict[str, float] | None, trunk_z: float, offset_y: float) -> None:
        data = self.world.data
        data.qpos[self.trunk + 0] = 0.0
        data.qpos[self.trunk + 1] = offset_y
        data.qpos[self.trunk + 2] = trunk_z
        data.qpos[self.trunk + 3 : self.trunk + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[self.trunk_dof : self.trunk_dof + 6] = 0.0
        for slot, wire_index in enumerate(self.to_wire):
            name = JOINT_NAMES[wire_index]
            value = HOME_POSE[wire_index] if pose is None else pose.get(name, HOME_POSE[wire_index])
            data.qpos[self.qpos_adr[slot]] = value
            data.qvel[self.qvel_adr[slot]] = 0.0
        self._hold_here()
        self._lift_clear()
        self._apply_torque()
        self.remember()

    def _lift_clear(self) -> None:
        """Raise the trunk until this duck no longer goes through the floor.

        A placement's trunk height is one robot's: HOME's 0.125 m puts a roller duck's wheels 13 mm
        into the floor, and the contact solver answers that by throwing it.
        """
        model, data = self.world.model, self.world.data
        mujoco.mj_forward(model, data)
        root = model.body_rootid[model.jnt_bodyid[self.trunk_joint]]
        deepest = 0.0
        for contact in data.contact[: data.ncon]:
            ours = (
                model.body_rootid[model.geom_bodyid[contact.geom1]] == root,
                model.body_rootid[model.geom_bodyid[contact.geom2]] == root,
            )
            if ours[0] != ours[1]:
                deepest = min(deepest, contact.dist)
        data.qpos[self.trunk + 2] -= deepest

    def steady(self) -> None:
        """Hold the trunk upright where it was placed, for the duck being brought up."""
        trunk, _ = self.held
        data = self.world.data
        data.qpos[self.trunk : self.trunk + 2] = trunk[:2]
        data.qpos[self.trunk + 3 : self.trunk + 7] = trunk[3:]
        data.qvel[self.trunk_dof : self.trunk_dof + 2] = 0.0
        data.qvel[self.trunk_dof + 3 : self.trunk_dof + 6] = 0.0

    def remember(self) -> None:
        data = self.world.data
        self.held = (
            data.qpos[self.trunk : self.trunk + 7].copy(),
            data.qpos[self.qpos_adr].copy(),
        )

    def restore(self) -> None:
        """Put this duck back where it was, for the one that has not been enabled yet."""
        if self.held is None:
            return
        trunk, joints = self.held
        data = self.world.data
        data.qpos[self.trunk : self.trunk + 7] = trunk
        data.qpos[self.qpos_adr] = joints
        data.qvel[self.trunk_dof : self.trunk_dof + 6] = 0.0
        data.qvel[self.qvel_adr] = 0.0

    # ── what the daemon sees ──────────────────────────────────────────────

    def sensors(self) -> dict:
        data = self.world.data
        with self.world.lock:
            sim_time = float(data.time)
            positions = data.qpos[self.qpos_adr].copy()
            velocities = data.qvel[self.qvel_adr].copy()
            force = data.actuator_force[self.actuator_slice].copy()
            quat = data.qpos[self.trunk + 3 : self.trunk + 7].copy()
            gyro = data.qvel[self.trunk_dof + 3 : self.trunk_dof + 6].copy()
            trunk = [float(v) for v in data.qpos[self.trunk : self.trunk + 3]]
            trunk_z = trunk[2]

        wire_pos = [0.0] * len(JOINT_NAMES)
        wire_vel = [0.0] * len(JOINT_NAMES)
        wire_cur = [0.0] * len(JOINT_NAMES)
        for slot, wire_index in enumerate(self.to_wire):
            wire_pos[wire_index] = float(positions[slot])
            wire_vel[wire_index] = float(velocities[slot])
            # Not calibrated against a real servo: a stand-in with the right shape, so a consumer
            # watching load sees load. Amps from a simulated torque would be a fiction with a unit.
            wire_cur[wire_index] = abs(float(force[slot])) * 100.0

        return {
            "positions": wire_pos,
            "velocities": wire_vel,
            "currents_ma": wire_cur,
            # **Not part of the protocol, and deliberately extra.** No robot can measure how high its
            # own trunk is, and serde ignores these on the daemon side. They are here because a tool
            # asking "did it stand up?" has no other way to know — a duck sitting on its bottom with
            # a vertical trunk has gravity [0, 0, -1] too — and because a simulator whose seconds are
            # not seconds ruins a policy silently.
            "trunk_z": trunk_z,
            # Where this duck is in the room. No robot knows that either — it is here so a simulated
            # radio can decide who is close enough to hear whom, which is the one thing a real BLE
            # advertisement gets for free and a faked one has to be told.
            "trunk": trunk,
            "sim_time": sim_time,
            "imu": {
                "gyro": [float(v) for v in gyro],
                "gravity": [float(v) for v in gravity_in_trunk(quat)],
                "quat": [float(v) for v in quat],
            },
        }

    def slow_sensors(self) -> dict:
        return {"volts": NOMINAL_VOLTS, "temps_c": [NOMINAL_TEMP_C] * len(JOINT_NAMES)}

    def depth(self) -> dict:
        """One 8x8 depth frame, in the units `tofd` publishes.

        Sixty-four ray casts, so this is the most expensive thing here — asked for at the sensor's
        own 15 Hz rather than the control loop's 50, exactly as the hardware is.
        """
        with self.world.lock:
            distance_mm, status = self.tof.frame(self.world.data)
        return {"rows": ROWS, "cols": COLS, "distance_mm": distance_mm, "status": status}

    # ── what the daemon commands ──────────────────────────────────────────

    def set_targets(self, wire_targets: list[float]) -> None:
        if len(wire_targets) != len(JOINT_NAMES):
            raise ValueError(f"expected {len(JOINT_NAMES)} targets, got {len(wire_targets)}")
        with self.world.lock:
            for slot, wire_index in enumerate(self.to_wire):
                if self.bam is not None:
                    self.delay.command[slot] = wire_targets[wire_index]
                else:
                    self.world.data.ctrl[self.actuators[slot]] = wire_targets[wire_index]

    def _hold_here(self) -> None:
        """Make the joints' present angles the target, so nothing is flung at a stale one."""
        data = self.world.data
        if self.bam is not None:
            self.bam.reset(data.qpos)
            self.delay.reset(data.qpos[self.qpos_adr])
        else:
            data.ctrl[self.actuator_slice] = data.qpos[self.qpos_adr]

    def actuate(self) -> None:
        """Once per physics step, under the world's lock: BAM's torque for this step.

        Torque off still runs the model and then zeroes the torque, so a limp joint keeps the
        gearbox's friction rather than swinging free.
        """
        if self.bam is None:
            return
        self.delay.apply(self.bam)
        self.bam.update()
        if not (self.torque_on and self.released):
            self.world.data.ctrl[self.bam.act_indexes] = 0.0

    def set_gain(self, kp: int) -> None:
        with self.world.lock:
            self.kp = float(kp)
            self._apply_torque()

    def set_torque(self, on: bool) -> None:
        with self.world.lock:
            self.torque_on = bool(on)
            if on:
                if not self.released:
                    self.steady_until = float(self.world.data.time) + self.steady_s
                self.released = True
                self._hold_here()
            self._apply_torque()

    def _apply_torque(self) -> None:
        """Torque off means limp, not frozen.

        Refusing to command a fallen robot only freezes it in the pose it fell in — which is why
        `RobotIo::set_gain` exists at all. Zero gain is the simulated equivalent of cutting power.
        The daemon's kp is a Dynamixel register value whose 200 is what BAM fitted the model's own
        gain to, so it is a ratio against 200 rather than a number in the same units.
        """
        if self.bam is not None:
            # A register value, which is exactly what BAM's firmware gain is.
            self.bam.model.actuator.kp = self.kp
            return
        scale = (self.kp / 200.0) if self.torque_on else 0.0
        model = self.world.model
        model.actuator_gainprm[self.actuator_slice, 0] = self._gain * scale
        model.actuator_biasprm[self.actuator_slice, 1] = -self._gain * scale


class Handler(socketserver.StreamRequestHandler):
    """One duck's daemon. One connection at a time, which is the real relationship too."""

    def handle(self) -> None:
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        body: Body = self.server.body
        print(f"== duck {body.index}: daemon connected from {self.client_address}", flush=True)
        for raw in self.rfile:
            try:
                answer = self.dispatch(body, json.loads(raw))
            except Exception as error:  # a bad frame must not take the simulator down with it
                answer = {"error": str(error)}
            self.wfile.write((json.dumps(answer) + "\n").encode())
            self.wfile.flush()
        print(f"== duck {body.index}: daemon disconnected", flush=True)

    def dispatch(self, body: Body, request: dict) -> dict:
        op = request.get("op")
        if op == "hello":
            asked = request.get("protocol")
            if asked != PROTOCOL:
                raise ValueError(
                    f"the daemon speaks protocol {asked} and this simulator speaks {PROTOCOL}"
                )
            return {"protocol": PROTOCOL}
        if op == "read":
            return body.sensors()
        if op == "write":
            body.set_targets(request["targets"])
            return {}
        if op == "gain":
            body.set_gain(int(request["kp"]))
            return {}
        if op == "torque":
            body.set_torque(bool(request["on"]))
            return {}
        if op == "slow":
            return body.slow_sensors()
        if op == "tof":
            return body.depth()
        raise ValueError(f"unknown op {op!r}")


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def run(world: World, headless: bool) -> None:
    """Step in real time.

    **Real time, not as fast as possible.** The daemon's loop is wall-clock and its health gate
    fails below 45 of 50 Hz, so a simulator running at its own pace does not merely look wrong — it
    makes every duck report unhealthy and the updater start rolling releases back.
    """
    viewer = None
    if not headless:
        try:
            import mujoco.viewer

            # No side panels: this window is for watching ducks, and everything the panels would
            # drive belongs to the daemons.
            viewer = mujoco.viewer.launch_passive(
                world.model, world.data, show_left_ui=False, show_right_ui=False
            )
        except Exception as error:
            print(f"== no viewer ({error}); running headless", flush=True)

    dt = world.model.opt.timestep
    # One control tick of world per pass: 20 ms, the same decimation `infer_policy.py` uses.
    batch = max(1, round(0.020 / dt))
    period = batch * dt
    # A frame every N passes, counted — not `data.time % 0.033`, which is float arithmetic on an
    # accumulating value and fires when it feels like it. 30 rather than 60: `viewer.sync()` copies
    # the scene on this thread, and with several ducks in it that is the difference between keeping
    # real time and not.
    passes_per_frame = max(1, round((1.0 / 30.0) / period))
    # The cameras, at their own rate — slower than the viewer and far slower than physics.
    eyes = [b for b in world.bodies if b.camera is not None]
    passes_per_eye = max(1, round((1.0 / CAMERA_FPS) / period))
    step = 0
    next_step = time.perf_counter()
    behind = 0
    try:
        while True:
            world.step(batch)
            if viewer is not None and not viewer.is_running():
                break
            next_step += period
            slack = next_step - time.perf_counter()
            # Only sleep when there is something worth sleeping for: `time.sleep` on a few
            # milliseconds overshoots by more than it waits.
            if slack > 0.002:
                time.sleep(slack)
            elif slack < -0.25:
                behind += 1
                print(
                    f"== behind real time by {-slack:.2f}s (x{behind}) — fewer ducks, or --headless",
                    flush=True,
                )
                next_step = time.perf_counter()
            step += 1
            if viewer is not None and step % passes_per_frame == 0:
                viewer.sync()
            if eyes and step % passes_per_eye == 0:
                for body in eyes:
                    if body.camera is not None:
                        body.camera.render(world)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--ducks", type=int, default=1, help="how many, sharing one world")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7801, help="the first duck's port; +1 each")
    parser.add_argument("--headless", action="store_true", help="no viewer window")
    parser.add_argument(
        "--cameras",
        default="",
        help="which ducks render a head camera, by letter — `a`, `a,c`, or `all`. Opt in, because a "
        "rendered frame costs 12 ms and four cameras is most of a core; four ducks without them is "
        "nothing. Each becomes a frame port at --frame-port + its index",
    )
    parser.add_argument("--frame-port", type=int, default=7901, help="the first camera's port")
    parser.add_argument("--camera-fps", type=int, default=CAMERA_FPS)
    parser.add_argument(
        "--limp",
        action="store_true",
        help="start with no torque, so a duck collapses where it stands — a robot found on the "
        "floor, which is what `robotd`'s seated-boot path is for",
    )
    parser.add_argument(
        "--keyframe",
        default="SIT",
        help="where to start. SIT is a duck folded on the floor, which is stable while it waits and "
        "which the standing policy rises from on its own. HOME is infer_policy.py's placement — "
        "home pose, trunk 0.125 m, upright — and STAND and FOLD are the scene's other poses",
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=None,
        help="write the world's qpos to this file once per control tick (JSON lines), so the run "
        "can be rendered afterwards without slowing the simulator down",
    )
    parser.add_argument(
        "--steady",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="hold each duck's trunk upright for this long after its first torque on, as a hand "
        "does while robotd ramps the joints to home. A roller duck needs it: on wheels no pose "
        "holds without the policy, and the ramp has none. 0, the default, lets go at torque on",
    )
    parser.add_argument(
        "--no-bam",
        action="store_true",
        help="the XML's position actuators instead of BAM's XL330 model; not what any policy was "
        "trained against",
    )
    parser.add_argument(
        "--plastic-gears",
        action="store_true",
        help="plastic-gear XL330 on every joint, as infer_policy.py's flag of the same name",
    )
    parser.add_argument(
        "--wheel-friction",
        type=float,
        default=WHEEL_FRICTIONLOSS,
        metavar="FRICTIONLOSS",
        help="bearing drag on a roller duck's passive wheels",
    )
    args = parser.parse_args()

    if not args.scene.exists():
        raise SystemExit(
            f"no scene at {args.scene}. Available:\n  "
            + "\n  ".join(sorted(p.name for p in SCENES.glob("scene*.xml")))
        )
    if args.ducks < 1:
        raise SystemExit("--ducks needs at least one duck")

    bam = None
    if not args.no_bam:
        bam = Bam(())
        if not args.plastic_gears:
            bam.per_joint_motors = bam.ip.BAM_PER_JOINT_MOTORS
    world = World(args.scene, args.ducks, bam=bam, wheel_frictionloss=args.wheel_friction)
    if args.record is not None:
        world.record_to(args.record, scene=str(args.scene.resolve()), ducks=args.ducks,
                        keyframe=args.keyframe)
    pose, trunk_z = pose_table(args.scene, args.keyframe)
    wanted = set()
    if args.cameras.strip() == "all":
        wanted = set(range(args.ducks))
    elif args.cameras.strip():
        wanted = {ord(c.strip()) - ord("a") for c in args.cameras.split(",") if c.strip()}
    servers = []
    for index in range(args.ducks):
        body = Body(world, index, limp=args.limp, steady_s=args.steady)
        body.place(pose, trunk_z, offset_y=index * SPACING)
        world.bodies.append(body)
        # Kinematics before anything can be asked for. `site_xpos` and `site_xmat` are unpopulated
        # until a forward pass has run — zero, not stale — and a ToF read that arrives first casts a
        # zero-length ray, which MuJoCo answers by aborting the process. Building a renderer takes
        # long enough that `tofd` won every time once cameras were switched on.
        mujoco.mj_forward(world.model, world.data)
        server = Server((args.host, args.port + index), Handler)
        server.body = body
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)

        if index in wanted:
            body.camera = Camera(world.model, f"{body.prefix}head_camera")
            frames = FrameServer((args.host, args.frame_port + index), FrameHandler)
            frames.camera = body.camera
            frames.fps = args.camera_fps
            threading.Thread(target=frames.serve_forever, daemon=True).start()
            servers.append(frames)

    actuator = "XML position actuators" if bam is None else (
        "BAM XL330" + (", plastic gears" if args.plastic_gears else ", metal gears per infer_policy"))
    print(f"== {args.scene.name}: {args.ducks} duck(s), starting at {args.keyframe} · {actuator}",
          flush=True)
    for index in range(args.ducks):
        eye = f" · camera on {args.host}:{args.frame_port + index}" if index in wanted else ""
        print(f"==   duck {index}: robotd --sim {args.host}:{args.port + index}{eye}", flush=True)

    run(world, headless=args.headless)


if __name__ == "__main__":
    main()
