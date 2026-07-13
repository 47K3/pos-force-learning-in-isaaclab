# B1+Z1 Isaac Lab migration

This directory ports the released B1+Z1 compliance training path from Isaac Gym Preview 4 to Isaac Lab 2.3.x.
The legacy implementation remains unchanged and can be used as a behavioral reference.

## What is migrated

- The Unitree B1 + Z1 URDF is imported at runtime and retains fixed links required by the foot and gripper sensors.
- The 19 joint position actions, legacy PD gains, action scaling, action delay, and motor-strength randomization.
- The 23 command values and the 87-value observation contract, including the 10-frame (870-value) policy history.
- The 16 privileged values used by concurrent state estimation: body velocity, dynamics factors, gripper force,
  friction, measured gripper position, and target gripper position.
- Binary position/force control, interpolated end-effector commands, virtual compliant contact, gait clocks,
  base velocity commands, active reward terms, termination conditions, rough terrain, pushes, and material randomization.
- The original PPO+CSE actor, critic, and supervised adaptation module through a Gymnasium compatibility adapter.
- JIT playback and quantitative evaluation for position-only, force-only, and mixed control.

The unused legacy ball, chair, bucket, and door paths are not registered because their referenced object assets are
not present in this repository. They are not part of the released `scripts/train.py` training path.

## Cloud setup

Use an Isaac Lab 2.3.2 image or checkout. From the repository root:

```bash
$ISAACLAB_PATH/isaaclab.sh -p -m pip install -e ./isaaclab
export B1_Z1_REPO_ROOT="$PWD"
```

Do not install the root `setup.py` into the Isaac Lab Python environment: it pins the old Isaac Gym-era NumPy version.
The migration package adds the repository root to `sys.path` when it needs the simulator-independent PPO+CSE modules.

## Train

Start with a small smoke test:

```bash
$ISAACLAB_PATH/isaaclab.sh -p isaaclab/scripts/train.py \
  --headless --device cuda:0 --num_envs 32 --max_iterations 2
```

Then run the full configuration:

```bash
$ISAACLAB_PATH/isaaclab.sh -p isaaclab/scripts/train.py \
  --headless --device cuda:0 --num_envs 4000 --max_iterations 100000
```

Checkpoints are written by the preserved runner under `tmp/legged_data/` and uploaded to Weights & Biases.

## Play

```bash
$ISAACLAB_PATH/isaaclab.sh -p isaaclab/scripts/play.py \
  --device cuda:0 --num_envs 9 --mode mixed \
  --checkpoint_dir ./tmp/legged_data
```

Use `--mode position` or `--mode force` to isolate either branch of the policy.

## Evaluate

```bash
$ISAACLAB_PATH/isaaclab.sh -p isaaclab/scripts/evaluate.py \
  --headless --device cuda:0 --num_envs 256 --episodes 1000 \
  --mode mixed --checkpoint_dir ./tmp/legged_data \
  --output ./tmp/evaluation/mixed.json
```

Run all three modes before selecting a checkpoint. The evaluator reports per-axis force errors, position/orientation
errors, velocity errors, maximum torque, and episode success rate.

## First cloud validation

The first run should deliberately use one environment with rendering and zero or few training iterations. Verify:

1. The URDF converter resolves all mesh paths and reports exactly 19 joints.
2. The four foot links and `gripperStator` remain separate bodies after conversion.
3. The robot stands without exploding for at least one episode.
4. Observation shapes are `policy=(N, 870)` and `critic=(N, 886)`; the final 16 critic values are the original
   privileged state consumed by PPO+CSE.
5. Force-mode environments receive visible gripper deflection and position-mode environments do not receive the
   virtual external force.

Isaac Gym and Isaac Lab use different PhysX and URDF importer versions. Reward curves are therefore expected to need
small gain or contact-parameter calibration even though the task contract and active reward weights are preserved.
