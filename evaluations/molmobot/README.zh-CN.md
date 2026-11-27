# MolmoBot评测

每张已分配GPU常驻一份模型，批量推理多个独立MolmoSpaces环境。环境在独立子进程中运行，渲染绑定到对应的物理GPU。模型只在动作chunk边界接收图像，模拟器在本地执行15个原生控制周期，并逐周期计算成功指标；同一场景后续trial复用模型和渲染器。

运行环境需要 MolmoSpaces、OpenPI、PyTorch、Ray、Gym、Gymnasium 和兼容的 FlashAttention 2。使用源码安装时，将对应包加入 `PYTHONPATH`。评测直接加载 RLinf checkpoint 及其保存的 canonical qtarget 归一化统计。

case manifest显式指定编译后的MuJoCo模型、完整初始状态、控制器状态、机器人和任务配置、相机投影。内部路径相对于manifest解析。已有冻结case可通过下面的命令迁移：

```bash
python -m rlinf.envs.sim.molmobot.manifest \
  --plan /path/to/PLAN.json --camera-contract /path/to/camera_contract.json \
  --output /path/to/case.json
```

通过标准入口评测 RLinf π0.5 的 SFT checkpoint。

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

16 Hz checkpoint 每次预测 16 步，模拟器按 66 ms 的周期执行其中转换后的 15 条命令。默认最多执行 500 个控制周期。

`env.eval.total_num_envs` 控制并行环境数。用 `env.eval.rollout_epoch` 分批评测，并行环境数乘以批次数应等于 case 和 seed 的配对数。比较 checkpoint 时使用相同的 case 和 seed。

标准评测 Runner 汇总指标，`trials/` 保存逐试次 JSON，包括接触、抬升和严格 pickup。严格 pickup 要求官方成功且抬升至少 5 cm 后持续 0.5 秒。
