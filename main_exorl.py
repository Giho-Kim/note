# pylint: disable=protected-access

"""
Trains agents on a static, offline dataset and
evaluates their performance periodically.
"""

import yaml
import torch
from argparse import ArgumentParser
import datetime
from pathlib import Path

from agents.base import OfflineReplayBuffer
from agents.workspaces import OfflineRLWorkspace
from agents.cql.agent import CQL
from agents.fb.agent import FB
from agents.cfb.agent import CFB
from agents.td3.agent import TD3
from agents.gciql.agent import GCIQL
from agents.sf.agent import SF
from agents.td_jepa.agent import TDJEPA
from agents.fb.replay_buffer import FBReplayBuffer
from metamotivo.agents.tilt import TiltLatentSelector
from rewards import RewardFunctionConstructor
from utils import set_seed_everywhere, BASE_DIR

parser = ArgumentParser()
parser.add_argument("algorithm", type=str)
parser.add_argument("domain_name", type=str)
parser.add_argument("exploration_algorithm", type=str)
parser.add_argument("--diagnostic_reference", type=str, default=None, help="Shared observation mean/scale NPZ; enables coverage/reward-gap logs and raw evaluation artifacts")
parser.add_argument("--tilt", action="store_true")
parser.add_argument("--actor-only", action="store_true", help="Use tilt-selected z only for the actor update (FB and TD-JEPA). Requires --tilt.")
parser.add_argument("--tilt_score_mode", choices=["leverage", "norm", "td"], default="leverage", help="norm: squared norm of the same embedding proxy; td: squared TD error of Q_z=F^T z on batch transitions (needs linear selection); both require --tilt")
parser.add_argument("--tilt_goal", dest="tilt_goal", action="store_true", default=None)
parser.add_argument("--no-tilt-goal", dest="tilt_goal", action="store_false", default=None)
parser.add_argument("--tilting_by_z", action="store_true")
parser.add_argument("--tilt_beta", type=float)
parser.add_argument("--tilt_temperature", type=float)
parser.add_argument("--tilt_temperature_start", type=float)
parser.add_argument("--tilt_temperature_end", type=float)
parser.add_argument("--tilt_candidate_multiplier", type=int)
parser.add_argument("--tilt_init_geom_ratio", type=float)
parser.add_argument("--tilt_ridge_alpha", type=float)
parser.add_argument("--tilt_ridge_min", type=float)
parser.add_argument("--tilt_start_step", type=int)
parser.add_argument("--tilt_refresh_interval", type=int)
parser.add_argument("--tilt_uniform_mix", type=float)
parser.add_argument("--tilt_linear", dest="tilt_linear", action="store_true", default=None)
parser.add_argument("--no-tilt-linear", dest="tilt_linear", action="store_false", default=None)
parser.add_argument("--tilt_free_compete", dest="tilt_free_compete", action="store_true", default=None)
parser.add_argument("--no-tilt-free-compete", dest="tilt_free_compete", action="store_false", default=None)
parser.add_argument("--wandb_logging", type=str, default="True")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--alpha", type=float, default=0.01)
parser.add_argument("--discount", type=float, default=0.98)
parser.add_argument("--z_dimension", type=int, default=50)
parser.add_argument("--weighted_cml", type=bool, default=False)
parser.add_argument("--total_action_samples", type=int, default=12)
parser.add_argument("--ood_action_weight", type=float, default=0.5)
parser.add_argument("--train_task", type=str)
parser.add_argument("--dataset_transitions", type=int, default=100000)
parser.add_argument("--eval_tasks", nargs="+", required=True)
parser.add_argument("--learning_steps", type=int, default=1000000)
parser.add_argument("--z_inference_steps", type=int, default=10000)
parser.add_argument("--collection_interval", type=int, default=0)
parser.add_argument("--collection_episodes", type=int, default=0)
parser.add_argument(
    "--initial_collection_episodes",
    type=int,
    default=None,
    help=(
        "Episodes to collect before the first training update when the replay "
        "buffer is empty. Defaults to --collection_episodes for backward "
        "compatibility."
    ),
)
parser.add_argument("--run_name", type=str, default=None)
parser.add_argument("--model_name", type=str, default=None)
parser.add_argument("--lagrange", type=str, default="True")
parser.add_argument("--target_conservative_penalty", type=float, default=50.0)
parser.add_argument("--action_condition_index", type=int)
parser.add_argument("--action_condition_value", type=float)
parser.add_argument("--cql_alpha", type=float, default=0.01)
parser.add_argument("--z_mix_ratio", type=float)
parser.add_argument("--verbose", action="store_true")
parser.add_argument("--save_every", action="store_true")
parser.add_argument("--checkpoint_path", type=str, default=None)
parser.add_argument("--actor_learning_rate", type=float, default=None)
parser.add_argument("--resume_step", type=int, default=0)
parser.add_argument("--eval_frequency", type=int, default=None)
parser.add_argument("--eval_rollouts", type=int, default=None)
parser.add_argument(
    "--replay_buffer_device",
    type=str,
    default=None,
    choices=["cpu", "gpu"],
    help=(
        "Where the offline replay buffer's storage tensors live. 'cpu' "
        "keeps the full dataset in host RAM and copies each "
        "sampled batch to the training device every step -- use this if "
        "the dataset doesn't fit in GPU memory. 'gpu' keeps the dataset "
        "resident on the training device, removing the per-step host<->"
        "device copy and CPU-side indexing cost, but requires the whole "
        "dataset to fit in GPU memory alongside the model."
    ),
)
args = parser.parse_args()
if args.actor_only and (not args.tilt or args.algorithm not in {"fb", "td_jepa"}):
    parser.error("--actor-only requires --tilt with fb or td_jepa")

if args.wandb_logging == "True":
    args.wandb_logging = True
elif args.wandb_logging == "False":
    args.wandb_logging = False
else:
    raise ValueError("wandb_logging must be either True or False")

if args.algorithm in ("vcfb"):
    args.vcfb = True
    args.mcfb = False
elif args.algorithm in ("mcfb"):
    args.vcfb = False
    args.mcfb = True

if args.lagrange == "True":
    args.lagrange = True
elif args.lagrange == "False":
    args.lagrange = False

# action condition for subsampling dataset
if args.action_condition_index is not None:
    args.action_condition = {args.action_condition_index: args.action_condition_value}
else:
    args.action_condition = None

working_dir = Path.cwd()
if args.tilt:
    if args.algorithm not in {"td_jepa", "fb", "vcfb", "mcfb"}:
        raise ValueError(f"--tilt is not supported for algorithm '{args.algorithm}'.")
if args.tilt_goal:
    if not args.tilt:
        raise ValueError("--tilt_goal requires --tilt.")
    if args.algorithm not in {"td_jepa", "fb"}:
        raise ValueError("--tilt_goal is only supported for td_jepa and fb.")

if args.algorithm in ("vcfb", "mcfb"):
    algo_dir = "calfb" if "cal" in args.algorithm else "cfb"
    config_path = working_dir / "agents" / algo_dir / "config.yaml"
    model_dir = working_dir / "agents" / algo_dir / "saved_models"
elif args.algorithm in ("sf-lap", "sf-hilp"):
    algo_dir = "sf"
    config_path = working_dir / "agents" / algo_dir / "config.yaml"
    model_dir = working_dir / "agents" / algo_dir / "saved_models"
elif args.algorithm == "td_jepa":
    config_path = working_dir / "agents" / args.algorithm / "config.yaml"
    model_dir = working_dir / "agents" / args.algorithm / "saved_models"
else:
    config_path = working_dir / "agents" / args.algorithm / "config.yaml"
    model_dir = working_dir / "agents" / algo_dir / "saved_models" if 'algo_dir' in locals() else working_dir / "agents" / args.algorithm / "saved_models"

time = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

with open(config_path, "rb") as f:
    config = yaml.safe_load(f)

cli_args = vars(args).copy()
tilt_beta_override = cli_args.pop("tilt_beta", None)
tilt_temperature_override = cli_args.pop("tilt_temperature", None)
tilt_temperature_start_override = cli_args.pop("tilt_temperature_start", None)
tilt_temperature_end_override = cli_args.pop("tilt_temperature_end", None)
tilt_candidate_multiplier_override = cli_args.pop("tilt_candidate_multiplier", None)
tilt_init_geom_ratio_override = cli_args.pop("tilt_init_geom_ratio", None)
tilt_ridge_alpha_override = cli_args.pop("tilt_ridge_alpha", None)
tilt_ridge_min_override = cli_args.pop("tilt_ridge_min", None)
tilt_start_step_override = cli_args.pop("tilt_start_step", None)
tilt_refresh_interval_override = cli_args.pop("tilt_refresh_interval", None)
tilt_uniform_mix_override = cli_args.pop("tilt_uniform_mix", None)
z_mix_ratio_override = cli_args.pop("z_mix_ratio", None)
eval_frequency_override = cli_args.pop("eval_frequency", None)
actor_learning_rate_override = cli_args.pop("actor_learning_rate", None)
eval_rollouts_override = cli_args.pop("eval_rollouts", None)
config.update(cli_args)
if eval_rollouts_override is not None:
    if eval_rollouts_override < 1:
        raise ValueError("eval_rollouts must be positive")
    config["eval_rollouts"] = eval_rollouts_override
tilt_defaults_active = args.tilt and args.algorithm in {"fb", "td_jepa"}
if args.replay_buffer_device is None:
    config["replay_buffer_device"] = "gpu" if tilt_defaults_active else "cpu"
for key, enabled in (
    ("tilt_goal", True),
    ("tilt_linear", True),
    ("tilt_free_compete", True),
):
    if cli_args[key] is None:
        config[key] = enabled if tilt_defaults_active else False
if z_mix_ratio_override is not None:
    config["z_mix_ratio"] = z_mix_ratio_override
if "z_mix_ratio" not in config:
    config["z_mix_ratio"] = 0.5
if eval_frequency_override is not None:
    if eval_frequency_override <= 0:
        raise ValueError("eval_frequency must be positive.")
    config["eval_frequency"] = eval_frequency_override
if actor_learning_rate_override is not None:
    config["actor_learning_rate"] = actor_learning_rate_override
    config["lr_actor"] = actor_learning_rate_override
if tilt_beta_override is not None:
    config["tilt_beta"] = tilt_beta_override
if tilt_temperature_start_override is not None:
    config["tilt_temperature_start"] = tilt_temperature_start_override
if tilt_temperature_end_override is not None:
    config["tilt_temperature_end"] = tilt_temperature_end_override
if tilt_candidate_multiplier_override is not None:
    if tilt_candidate_multiplier_override <= 0:
        raise ValueError("tilt_candidate_multiplier must be positive.")
    config["tilt_candidate_multiplier"] = tilt_candidate_multiplier_override
if tilt_init_geom_ratio_override is not None:
    config["tilt_init_geom_ratio"] = tilt_init_geom_ratio_override
if tilt_ridge_alpha_override is not None:
    config["tilt_ridge_alpha"] = tilt_ridge_alpha_override
if tilt_ridge_min_override is not None:
    config["tilt_ridge_min"] = tilt_ridge_min_override
if (
    tilt_temperature_override is not None
    and tilt_temperature_start_override is None
    and tilt_temperature_end_override is None
):
    config["tilt_temperature"] = tilt_temperature_override
    config["tilt_temperature_start"] = tilt_temperature_override
    config["tilt_temperature_end"] = tilt_temperature_override
elif tilt_temperature_override is not None:
    config["tilt_temperature"] = tilt_temperature_override

if "tilt_init_geom_ratio" not in config:
    config["tilt_init_geom_ratio"] = None
if "tilt_ridge_alpha" not in config:
    config["tilt_ridge_alpha"] = 1e-3 if config["algorithm"] == "td_jepa" else 1e-1
if "tilt_ridge_min" not in config:
    config["tilt_ridge_min"] = 1e-8
if tilt_start_step_override is not None:
    config["tilt_start_step"] = tilt_start_step_override
if "tilt_start_step" not in config:
    config["tilt_start_step"] = 0
if tilt_refresh_interval_override is not None:
    if tilt_refresh_interval_override <= 0:
        raise ValueError("tilt_refresh_interval must be positive.")
    config["tilt_refresh_interval"] = tilt_refresh_interval_override
if "tilt_refresh_interval" not in config:
    config["tilt_refresh_interval"] = 1
if tilt_uniform_mix_override is not None:
    config["tilt_uniform_mix"] = tilt_uniform_mix_override
if "tilt_uniform_mix" not in config:
    config["tilt_uniform_mix"] = 0.5
if "tilt_linear" not in config:
    config["tilt_linear"] = False

if tilt_defaults_active:
    is_jaco = args.domain_name.lower() == "jaco"
    tilt_defaults = {
        "tilt_candidate_multiplier": (tilt_candidate_multiplier_override, 10),
        "tilt_init_geom_ratio": (tilt_init_geom_ratio_override, 0.96 if is_jaco else 0.99),
        "tilt_ridge_alpha": (tilt_ridge_alpha_override, 1e-2),
        "tilt_ridge_min": (tilt_ridge_min_override, 1e-8),
        "tilt_start_step": (tilt_start_step_override, 20000 if is_jaco or args.domain_name.lower() == "point_mass_maze" else 200000),
        "tilt_refresh_interval": (tilt_refresh_interval_override, 5),
        "tilt_uniform_mix": (tilt_uniform_mix_override, 0.1),
    }
    for key, (override, default) in tilt_defaults.items():
        if override is None:
            config[key] = default
    if actor_learning_rate_override is None:
        config["actor_learning_rate"] = 1e-4
        config["lr_actor"] = 1e-4

config["device"] = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_built() else "cpu")
)
config["storage_device"] = (
    config["device"] if config["replay_buffer_device"] == "gpu" else torch.device("cpu")
)

if (
    config["collection_interval"] < 0
    or config["collection_episodes"] < 0
    or (
        config["initial_collection_episodes"] is not None
        and config["initial_collection_episodes"] < 0
    )
):
    raise ValueError(
        "collection_interval, collection_episodes, and "
        "initial_collection_episodes must be >= 0."
    )
if (config["collection_interval"] == 0) != (config["collection_episodes"] == 0):
    raise ValueError(
        "collection_interval and collection_episodes must both be set, or both be 0."
    )

set_seed_everywhere(config["seed"])

# setup dataset
dataset_path = (
    BASE_DIR
    / "datasets"
    / config["domain_name"]
    / config["exploration_algorithm"]
    / "dataset.npz"
)
if config["algorithm"] in ("fb", "vcfb", "mcfb", "sf-lap", "td_jepa"):
    relabel = False
else:
    relabel = True

# setup multi-reward environment
reward_constructor = RewardFunctionConstructor(
    domain_name=config["domain_name"],
    task_names=config["eval_tasks"],
    seed=config["seed"],
    device=config["device"],
)

if config["domain_name"] == "jaco":
    observation_length = reward_constructor._env.observation_spec().shape[
        0
    ]  # pylint: disable=protected-access
    action_length = reward_constructor._env.action_spec().shape[
        0
    ]  # pylint: disable=protected-access
    action_range = [-1.0, 1.0]
else:
    observation_length = reward_constructor._env.observation_spec()[
        "observations"
    ].shape[
        0
    ]  # pylint: disable=protected-access
    action_length = reward_constructor._env.action_spec().shape[
        0
    ]  # pylint: disable=protected-access
    action_range = [
        reward_constructor._env.action_spec().minimum[
            0
        ],  # pylint: disable=protected-access
        reward_constructor._env.action_spec().maximum[
            0
        ],  # pylint: disable=protected-access
    ]

if config["algorithm"] == "cql":
    agent = CQL(
        observation_length=observation_length,
        action_length=action_length,
        device=config["device"],
        name=config["name"],
        batch_size=config["batch_size"],
        discount=config["discount"],
        critic_hidden_dimension=config["critic_hidden_dimension"],
        critic_hidden_layers=config["critic_hidden_layers"],
        critic_betas=config["critic_betas"],
        critic_tau=config["critic_tau"],
        critic_learning_rate=config["critic_learning_rate"],
        critic_target_update_frequency=config["critic_target_update_frequency"],
        actor_hidden_dimension=config["actor_hidden_dimension"],
        actor_hidden_layers=config["actor_hidden_layers"],
        actor_betas=config["actor_betas"],
        actor_learning_rate=config["actor_learning_rate"],
        actor_log_std_bounds=config["actor_log_std_bounds"],
        alpha_learning_rate=config["alpha_learning_rate"],
        alpha_betas=config["alpha_betas"],
        actor_update_frequency=config["actor_update_frequency"],
        init_temperature=config["init_temperature"],
        learnable_temperature=config["learnable_temperature"],
        activation=config["activation"],
        action_range=action_range,
        normalisation_samples=None,
        cql_n_samples=config["cql_n_samples"],
        cql_lagrange=config["lagrange"],
        cql_alpha=config["cql_alpha"],
        cql_target_penalty=config["target_conservative_penalty"],
    )

    replay_buffer = FBReplayBuffer(
        reward_constructor=reward_constructor,
        dataset_path=dataset_path,
        transitions=config["dataset_transitions"],
        relabel=relabel,
        task=config["train_task"],
        device=config["device"],
        discount=config["discount"],
        action_condition=config["action_condition"],
        storage_device=config["storage_device"],
    )

    z_inference_steps = None
    train_std = None
    eval_std = None

elif config["algorithm"] == "td3":
    agent = TD3(
        observation_length=observation_length,
        action_length=action_length,
        device=config["device"],
        name=config["name"],
        critic_hidden_dimension=config["critic_hidden_dimension"],
        critic_hidden_layers=config["critic_hidden_layers"],
        critic_learning_rate=config["critic_learning_rate"],
        critic_activation=config["activation"],
        actor_hidden_dimension=config["actor_hidden_dimension"],
        actor_hidden_layers=config["actor_hidden_layers"],
        actor_learning_rate=config["actor_learning_rate"],
        actor_activation=config["activation"],
        std_dev_clip=config["std_dev_clip"],
        std_dev_schedule=config["std_dev_schedule"],
        batch_size=config["batch_size"],
        discount=config["discount"],
        tau=config["critic_tau"],
    )

    replay_buffer = FBReplayBuffer(
        reward_constructor=reward_constructor,
        dataset_path=dataset_path,
        transitions=config["dataset_transitions"],
        relabel=relabel,
        task=config["train_task"],
        device=config["device"],
        discount=config["discount"],
        action_condition=config["action_condition"],
        storage_device=config["storage_device"],
    )

    z_inference_steps = None
    train_std = None
    eval_std = None

elif config["algorithm"] == "td_jepa":
    if config["domain_name"] == "point_mass_maze":
        config["discount"] = 0.99

    agent = TDJEPA(
        observation_length=observation_length,
        action_length=action_length,
        device=config["device"],
        name=config["name"],
        batch_size=config["batch_size"],
        discount=config["discount"],
        lr_predictor=config["lr_predictor"],
        lr_phi=config["lr_phi"],
        lr_psi=config["lr_psi"],
        lr_actor=config["lr_actor"],
        weight_decay=config["weight_decay"],
        encoder_target_tau=config["encoder_target_tau"],
        predictor_target_tau=config["predictor_target_tau"],
        phi_ortho_coef=config["phi_ortho_coef"],
        psi_ortho_coef=config["psi_ortho_coef"],
        train_goal_ratio=config["train_goal_ratio"],
        predictor_pessimism_penalty=config["predictor_pessimism_penalty"],
        actor_pessimism_penalty=config["actor_pessimism_penalty"],
        stddev_clip=config["stddev_clip"],
        bc_coeff=config["bc_coeff"],
        log_eigvals=config["log_eigvals"],
        scale_train_goals=config["scale_train_goals"],
        learning_steps=config["learning_steps"],
        tilt=config["tilt"],
        tilting_by_z=config["tilting_by_z"],
        tilt_beta=config["tilt_beta"],
        tilt_temperature=config["tilt_temperature"],
        tilt_temperature_start=config["tilt_temperature_start"],
        tilt_temperature_end=config["tilt_temperature_end"],
        tilt_candidate_multiplier=config["tilt_candidate_multiplier"],
        tilt_init_geom_ratio=config["tilt_init_geom_ratio"],
        tilt_ridge_alpha=config["tilt_ridge_alpha"],
        tilt_ridge_min=config["tilt_ridge_min"],
        tilt_start_step=config["tilt_start_step"],
        tilt_goal=config["tilt_goal"],
        tilt_refresh_interval=config["tilt_refresh_interval"],
        tilt_uniform_mix=config["tilt_uniform_mix"],
        tilt_linear=config["tilt_linear"],
        tilt_free_compete=config["tilt_free_compete"],
        actor_std=config["actor_std"],
        actor_use_full_encoder=config["actor_use_full_encoder"],
        symmetric=config["symmetric"],
        compile=config["compile"],
        phi_dim=config["phi_dim"],
        psi_dim=config["psi_dim"],
        norm_z=config["norm_z"],
        rgb_encoder_name=config["rgb_encoder_name"],
        augmentator_name=config["augmentator_name"],
        phi_predictor_hidden_dim=config["phi_predictor_hidden_dim"],
        phi_predictor_hidden_layers=config["phi_predictor_hidden_layers"],
        phi_predictor_embedding_layers=config["phi_predictor_embedding_layers"],
        phi_predictor_num_parallel=config["phi_predictor_num_parallel"],
        psi_predictor_hidden_dim=config["psi_predictor_hidden_dim"],
        psi_predictor_hidden_layers=config["psi_predictor_hidden_layers"],
        psi_predictor_embedding_layers=config["psi_predictor_embedding_layers"],
        psi_predictor_num_parallel=config["psi_predictor_num_parallel"],
        phi_mlp_hidden_dim=config["phi_mlp_hidden_dim"],
        phi_mlp_hidden_layers=config["phi_mlp_hidden_layers"],
        phi_mlp_norm=config["phi_mlp_norm"],
        psi_mlp_hidden_dim=config["psi_mlp_hidden_dim"],
        psi_mlp_hidden_layers=config["psi_mlp_hidden_layers"],
        psi_mlp_norm=config["psi_mlp_norm"],
        actor_hidden_dim=config["actor_hidden_dim"],
        actor_hidden_layers=config["actor_hidden_layers"],
        actor_embedding_layers=config["actor_embedding_layers"],
    )

    replay_buffer = FBReplayBuffer(
        reward_constructor=reward_constructor,
        dataset_path=dataset_path,
        transitions=config["dataset_transitions"],
        relabel=relabel,
        task=config["train_task"],
        device=config["device"],
        discount=config["discount"],
        action_condition=config["action_condition"],
        storage_device=config["storage_device"],
    )

    z_inference_steps = config["z_inference_steps"]
    train_std = None
    eval_std = None

elif config["algorithm"] == "fb":

    if config["domain_name"] == "point_mass_maze":
        config["discount"] = 0.99
        config["z_dimension"] = 100

    agent = FB(
        observation_length=observation_length,
        action_length=action_length,
        preprocessor_hidden_dimension=config["preprocessor_hidden_dimension"],
        preprocessor_output_dimension=config["preprocessor_output_dimension"],
        preprocessor_hidden_layers=config["preprocessor_hidden_layers"],
        forward_hidden_dimension=config["forward_hidden_dimension"],
        forward_hidden_layers=config["forward_hidden_layers"],
        forward_number_of_features=config["forward_number_of_features"],
        backward_hidden_dimension=config["backward_hidden_dimension"],
        backward_hidden_layers=config["backward_hidden_layers"],
        actor_hidden_dimension=config["actor_hidden_dimension"],
        actor_hidden_layers=config["actor_hidden_layers"],
        preprocessor_activation=config["preprocessor_activation"],
        forward_activation=config["forward_activation"],
        backward_activation=config["backward_activation"],
        actor_activation=config["actor_activation"],
        z_dimension=config["z_dimension"],
        critic_learning_rate=config["critic_learning_rate"],
        actor_learning_rate=config["actor_learning_rate"],
        learning_rate_coefficient=config["learning_rate_coefficient"],
        orthonormalisation_coefficient=config["orthonormalisation_coefficient"],
        discount=config["discount"],
        batch_size=config["batch_size"],
        z_mix_ratio=config["z_mix_ratio"],
        gaussian_actor=config["gaussian_actor"],
        std_dev_clip=config["std_dev_clip"],
        std_dev_schedule=config["std_dev_schedule"],
        tau=config["tau"],
        learning_steps=config["learning_steps"],
        tilt=config["tilt"],
        tilting_by_z=config["tilting_by_z"],
        tilt_beta=config["tilt_beta"],
        tilt_temperature=config["tilt_temperature"],
        tilt_temperature_start=config["tilt_temperature_start"],
        tilt_temperature_end=config["tilt_temperature_end"],
        tilt_candidate_multiplier=config["tilt_candidate_multiplier"],
        tilt_init_geom_ratio=config["tilt_init_geom_ratio"],
        tilt_ridge_alpha=config["tilt_ridge_alpha"],
        tilt_ridge_min=config["tilt_ridge_min"],
        tilt_start_step=config["tilt_start_step"],
        tilt_goal=config["tilt_goal"],
        tilt_refresh_interval=config["tilt_refresh_interval"],
        tilt_uniform_mix=config["tilt_uniform_mix"],
        tilt_linear=config["tilt_linear"],
        tilt_free_compete=config["tilt_free_compete"],
        device=config["device"],
        name=config["name"],
    )

    replay_buffer = FBReplayBuffer(
        reward_constructor=reward_constructor,
        dataset_path=dataset_path,
        transitions=config["dataset_transitions"],
        relabel=relabel,
        task=config["train_task"],
        device=config["device"],
        discount=config["discount"],
        action_condition=config["action_condition"],
        storage_device=config["storage_device"],
    )

    z_inference_steps = config["z_inference_steps"]
    train_std = config["std_dev_schedule"]
    eval_std = config["std_dev_eval"]


elif config["algorithm"] in ("vcfb", "mcfb"):
    if config["domain_name"] == "point_mass_maze":
        config["discount"] = 0.99
        config["z_dimension"] = 100

    agent = CFB(
        observation_length=observation_length,
        action_length=action_length,
        preprocessor_hidden_dimension=config["preprocessor_hidden_dimension"],
        preprocessor_output_dimension=config["preprocessor_output_dimension"],
        preprocessor_hidden_layers=config["preprocessor_hidden_layers"],
        forward_hidden_dimension=config["forward_hidden_dimension"],
        forward_hidden_layers=config["forward_hidden_layers"],
        forward_number_of_features=config["forward_number_of_features"],
        backward_hidden_dimension=config["backward_hidden_dimension"],
        backward_hidden_layers=config["backward_hidden_layers"],
        actor_hidden_dimension=config["actor_hidden_dimension"],
        actor_hidden_layers=config["actor_hidden_layers"],
        preprocessor_activation=config["preprocessor_activation"],
        forward_activation=config["forward_activation"],
        backward_activation=config["backward_activation"],
        actor_activation=config["actor_activation"],
        z_dimension=config["z_dimension"],
        actor_learning_rate=config["actor_learning_rate"],
        critic_learning_rate=config["critic_learning_rate"],
        learning_rate_coefficient=config["learning_rate_coefficient"],
        orthonormalisation_coefficient=config["orthonormalisation_coefficient"],
        discount=config["discount"],
        batch_size=config["batch_size"],
        z_mix_ratio=config["z_mix_ratio"],
        gaussian_actor=config["gaussian_actor"],
        std_dev_clip=config["std_dev_clip"],
        std_dev_schedule=config["std_dev_schedule"],
        tau=config["tau"],
        device=config["device"],
        vcfb=config["vcfb"],
        mcfb=config["mcfb"],
        total_action_samples=config["total_action_samples"],
        ood_action_weight=config["ood_action_weight"],
        alpha=config["alpha"],
        target_conservative_penalty=config["target_conservative_penalty"],
        lagrange=config["lagrange"],
        learning_steps=config["learning_steps"],
        tilt=config["tilt"],
        tilting_by_z=config["tilting_by_z"],
        tilt_beta=config["tilt_beta"],
        tilt_temperature=config["tilt_temperature"],
        tilt_temperature_start=config["tilt_temperature_start"],
        tilt_temperature_end=config["tilt_temperature_end"],
        tilt_candidate_multiplier=config["tilt_candidate_multiplier"],
        tilt_init_geom_ratio=config["tilt_init_geom_ratio"],
        tilt_ridge_alpha=config["tilt_ridge_alpha"],
        tilt_ridge_min=config["tilt_ridge_min"],
        tilt_start_step=config["tilt_start_step"],
        tilt_refresh_interval=config["tilt_refresh_interval"],
        tilt_uniform_mix=config["tilt_uniform_mix"],
        tilt_linear=config["tilt_linear"],
        tilt_free_compete=config["tilt_free_compete"],
    )

    replay_buffer = FBReplayBuffer(
        reward_constructor=reward_constructor,
        dataset_path=dataset_path,
        transitions=config["dataset_transitions"],
        relabel=relabel,
        task=config["train_task"],
        device=config["device"],
        discount=config["discount"],
        action_condition=config["action_condition"],
        storage_device=config["storage_device"],
    )

    z_inference_steps = config["z_inference_steps"]
    train_std = config["std_dev_schedule"]
    eval_std = config["std_dev_eval"]

elif config["algorithm"] == "gciql":
    agent = GCIQL(
        observation_length=observation_length,
        action_length=action_length,
        device=config["device"],
        name=config["name"],
        critic_hidden_dimension=config["critic_hidden_dimension"],
        critic_hidden_layers=config["critic_hidden_layers"],
        critic_activation=config["activation"],
        actor_hidden_dimension=config["actor_hidden_dimension"],
        actor_hidden_layers=config["actor_hidden_layers"],
        actor_learning_rate=config["actor_learning_rate"],
        actor_activation=config["activation"],
        batch_size=config["batch_size"],
        discount=config["discount"],
        tau=config["critic_tau"],
        actor_update_frequency=config["actor_update_frequency"],
        temperature=config["temperature"],
        expectile=config["expectile"],
        value_learning_rate=config["value_learning_rate"],
        critic_target_update_frequency=config["critic_target_update_frequency"],
    )

    # load buffer
    replay_buffer = FBReplayBuffer(
        reward_constructor=reward_constructor,
        dataset_path=dataset_path,
        transitions=config["dataset_transitions"],
        relabel=relabel,
        task=config["train_task"],
        device=config["device"],
        discount=config["discount"],
        action_condition=config["action_condition"],
        storage_device=config["storage_device"],
    )

    z_inference_steps = config["z_inference_steps"]
    train_std = None
    eval_std = None

elif config["algorithm"] == "sf-lap":
    if config["domain_name"] == "point_mass_maze":
        config["discount"] = 0.99
        config["z_dimension"] = 100

    agent = SF(
        observation_length=observation_length,
        action_length=action_length,
        preprocessor_hidden_dimension=config["preprocessor_hidden_dimension"],
        preprocessor_output_dimension=config["preprocessor_output_dimension"],
        preprocessor_hidden_layers=config["preprocessor_hidden_layers"],
        forward_hidden_dimension=config["forward_hidden_dimension"],
        forward_hidden_layers=config["forward_hidden_layers"],
        forward_number_of_features=config["forward_number_of_features"],
        features_hidden_dimension=config["features_hidden_dimension"],
        features_hidden_layers=config["features_hidden_layers"],
        features_activation=config["features_activation"],
        actor_hidden_dimension=config["actor_hidden_dimension"],
        actor_hidden_layers=config["actor_hidden_layers"],
        preprocessor_activation=config["preprocessor_activation"],
        forward_activation=config["forward_activation"],
        actor_activation=config["actor_activation"],
        z_dimension=config["z_dimension"],
        sf_learning_rate=config["sf_learning_rate"],
        feature_learning_rate=config["feature_learning_rate"],
        actor_learning_rate=config["actor_learning_rate"],
        batch_size=config["batch_size"],
        gaussian_actor=config["gaussian_actor"],
        std_dev_clip=config["std_dev_clip"],
        std_dev_schedule=config["std_dev_schedule"],
        tau=config["tau"],
        device=config["device"],
        name=config["name"],
        z_mix_ratio=config["z_mix_ratio"],
        q_loss=True,
    )

    replay_buffer = FBReplayBuffer(
        reward_constructor=reward_constructor,
        dataset_path=dataset_path,
        transitions=config["dataset_transitions"],
        relabel=relabel,
        task=config["train_task"],
        device=config["device"],
        discount=config["discount"],
        action_condition=config["action_condition"],
        storage_device=config["storage_device"],
    )

    z_inference_steps = config["z_inference_steps"]
    train_std = config["std_dev_schedule"]
    eval_std = config["std_dev_eval"]

else:
    raise NotImplementedError(f"Algorithm {config['algorithm']} not implemented")

if config["checkpoint_path"] is not None:
    checkpoint_path = Path(config["checkpoint_path"])
    print(f"Loading agent checkpoint from {checkpoint_path}")
    if isinstance(agent, TDJEPA) and checkpoint_path.is_dir():
        # Backward compatibility for TD-JEPA checkpoints created before its
        # checkpoint format was aligned with FB's single-file pickle format.
        agent.load(checkpoint_path)
    else:
        agent = torch.load(
            checkpoint_path,
            map_location=config["device"],
            weights_only=False,
        )
        agent.to(config["device"])
        if isinstance(agent, TDJEPA):
            # The vendored agent is held by the wrapper rather than
            # registered as a torch child module, so move it explicitly.
            agent.device = config["device"]
            agent.agent._model.to(config["device"])  # pylint: disable=protected-access
        else:
            agent._device = config["device"]  # pylint: disable=protected-access
    # checkpoint saves overwrite agent._name with the (int) step number just
    # before pickling (see OfflineRLWorkspace.train), which then breaks
    # wandb.init(tags=[agent.name]) on resume -- restore the algorithm name.
    agent._name = config["name"]  # pylint: disable=protected-access
    agent.train()

    # A pickled checkpoint carries whatever tilt state it was saved with --
    # loading it here overwrites the freshly-constructed `agent` above, so any
    # --tilt* flags passed to *this* invocation would otherwise be silently
    # dropped. Re-sync the tilt config and (re)build the selector from the
    # current CLI args whenever this run asks for tilt.
    if isinstance(agent, FB) and config["tilt"]:
        agent._tilting_by_z = config["tilting_by_z"]
        agent._tilt_ridge_alpha = config["tilt_ridge_alpha"]
        agent._tilt_ridge_min = config["tilt_ridge_min"]
        agent._tilt_start_step = config["tilt_start_step"]
        agent._tilt_goal = config["tilt_goal"]
        agent._tilt_refresh_interval = max(1, config["tilt_refresh_interval"])
        agent._tilt_temperature_start = config["tilt_temperature_start"]
        agent._tilt_temperature_end = config["tilt_temperature_end"]
        if agent.tilt is not None:
            agent.tilt.uniform_mix = config["tilt_uniform_mix"]
            agent.tilt.linear = config["tilt_linear"]
        if agent.tilt is None:
            # Snapshot/restore RNG state around this build so it has zero
            # effect on the shared torch/cuda RNG stream -- otherwise
            # workspace.train()'s z-inference sampling right after this would
            # silently depend on whether --tilt was passed, breaking
            # tilt on/off as a controlled comparison.
            cpu_rng_state = torch.get_rng_state()
            cuda_rng_state = (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            )
            agent.tilt = TiltLatentSelector(
                z=agent.sample_z(size=agent.batch_size),
                beta=config["tilt_beta"],
                temperature=config["tilt_temperature"],
                candidate_multiplier=config["tilt_candidate_multiplier"],
                init_geom_ratio=config["tilt_init_geom_ratio"],
                uniform_mix=config["tilt_uniform_mix"],
                linear=config["tilt_linear"],
            )
            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)
    elif isinstance(agent, TDJEPA) and config["tilt"]:
        # Loading replaces the wrapper's freshly configured inner agent with
        # the checkpoint's saved configuration. Rebuild tilt from the current
        # invocation's CLI/config values, matching the FB resume behavior.
        agent.agent.enable_tilt(
            tilt_beta=config["tilt_beta"],
            tilt_temperature=config["tilt_temperature"],
            tilt_temperature_start=config["tilt_temperature_start"],
            tilt_temperature_end=config["tilt_temperature_end"],
            tilt_candidate_multiplier=config["tilt_candidate_multiplier"],
            tilt_init_geom_ratio=config["tilt_init_geom_ratio"],
            tilt_ridge_alpha=config["tilt_ridge_alpha"],
            tilt_ridge_min=config["tilt_ridge_min"],
            tilt_start_step=config["tilt_start_step"],
            tilting_by_z=config["tilting_by_z"],
            tilt_goal=config["tilt_goal"],
            tilt_refresh_interval=config["tilt_refresh_interval"],
            tilt_uniform_mix=config["tilt_uniform_mix"],
            tilt_linear=config["tilt_linear"],
            tilt_free_compete=config["tilt_free_compete"],
        )

if config["tilt_score_mode"] != "leverage" and (not config["tilt"] or config["tilting_by_z"]):
    raise ValueError(f"{config['tilt_score_mode']} ablation requires --tilt and embedding scoring (no --tilting_by_z)")
if config["tilt_score_mode"] == "td" and not config["tilt_linear"]:
    # Raw squared TD errors have no fixed scale, so a softmax temperature is
    # meaningless; linear (p proportional to score) is scale-invariant.
    raise ValueError("td ablation requires linear tilt selection (--tilt_linear)")
if isinstance(agent, TDJEPA):
    agent.agent._tilt_actor_only = config["actor_only"]
elif isinstance(agent, FB):
    agent._tilt_actor_only = config["actor_only"]

if isinstance(agent, (FB, TDJEPA)) and agent.tilt is not None:
    agent.tilt.score_mode = config["tilt_score_mode"]
    agent.tilt.diagnostics_enabled = bool(config["diagnostic_reference"])

workspace = OfflineRLWorkspace(
    reward_constructor=reward_constructor,
    learning_steps=config["learning_steps"],
    model_dir=model_dir,
    eval_frequency=config["eval_frequency"],
    eval_rollouts=config["eval_rollouts"],
    z_inference_steps=z_inference_steps,
    train_std=train_std,
    eval_std=eval_std,
    wandb_logging=config["wandb_logging"],
    device=config["device"],
    collection_interval=config["collection_interval"],
    collection_episodes=config["collection_episodes"],
    initial_collection_episodes=config["initial_collection_episodes"],
    verbose=config.get("verbose", False),
    save_every=config.get("save_every", False),
)

if config["diagnostic_reference"] and not isinstance(agent, (FB, TDJEPA)):
    raise ValueError("Coverage/reward-gap diagnostics currently support FB and TD-JEPA")
if config["diagnostic_reference"] and config["eval_rollouts"] < 2:
    raise ValueError("Reward-gap diagnostics require at least two evaluation episodes")
workspace.diagnostic_reference = config["diagnostic_reference"]

if __name__ == "__main__":

    checkpoint_run_name = (
        config.get("model_name")
        or config.get("run_name")
        or (
            f"{config['domain_name']}_{config['exploration_algorithm']}_"
            f"seed{config['seed']}_{time}"
        )
    )
    checkpoint_dir = model_dir / "checkpoints" / checkpoint_run_name
    workspace.diagnostic_output_dir = checkpoint_dir / "diagnostics"
    print(f"Saving best and final checkpoints to {checkpoint_dir}")

    workspace.train(
        agent=agent,
        tasks=config["eval_tasks"],
        agent_config=config,
        replay_buffer=replay_buffer,
        start_step=config["resume_step"],
        extra_checkpoint_dir=checkpoint_dir,
        best_checkpoint_dir=checkpoint_dir,
    )
