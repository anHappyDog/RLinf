# MolmoBot evaluation

This evaluation keeps one policy on each allocated GPU and batches independent
MolmoSpaces episodes. Each episode runs in an isolated subprocess on the same
physical GPU for rendering. The policy receives images at chunk boundaries;
the simulator executes the 15 native commands locally and measures success at
every control tick. Models and renderers remain loaded across trials.

Use an environment containing MolmoSpaces, OpenPI, PyTorch, Ray, Gym,
Gymnasium, and a compatible FlashAttention 2 build. Add editable checkouts
to `PYTHONPATH`. Evaluation loads the RLinf checkpoint and its saved
canonical qtarget normalization.

A case manifest names its compiled MuJoCo model, complete frozen reset state,
controller state, robot/task configuration and camera projection. Paths inside
it are resolved relative to the manifest. To migrate an existing frozen case:

```bash
python -m rlinf.envs.sim.molmobot.manifest \
  --plan /path/to/PLAN.json --camera-contract /path/to/camera_contract.json \
  --output /path/to/case.json
```

Run an RLinf π0.5 SFT checkpoint using the standard evaluation launcher:

```bash
RLINF_LOG_DIR=/path/to/results bash evaluations/run_eval.sh molmobot molmobot_eval \
  rollout.model.model_path=/path/to/checkpoints/global_step_768 \
  rollout.model.openpi.gripper_geometry_path=/path/to/molmo_gripper_geometry.npz \
  'env.eval.case_manifests=[/path/to/case.json]' \
  'env.eval.seeds=[0,1,2,3]' \
  cluster.component_placement.env=0-3 \
  cluster.component_placement.rollout=0-3 \
  env.eval.total_num_envs=4
```

For a 16 Hz checkpoint, each query predicts 16 actions and the simulator
executes 15 commands on its 66 ms grid. The default limit is 500 control ticks.

`env.eval.total_num_envs` sets the number of parallel environments. Set
`env.eval.rollout_epoch` so their product equals the number of case and seed
pairs. Use the same cases and seeds when comparing checkpoints.

The standard evaluation runner logs aggregate metrics. Per-trial JSON files
are saved under `trials/`, including contact, lift and strict pickup. Strict
pickup requires official success and a 5 cm lift held for at least 0.5 s.
