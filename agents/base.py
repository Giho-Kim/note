# pylint: disable=W0212

"""Module for holding abstract base classes for all agents."""

import abc
import os

os.environ.setdefault("WANDB_CONSOLE", "off")
os.environ.setdefault("WANDB_DISABLE_CODE", "true")
os.environ.setdefault("WANDB_DISABLE_GIT", "true")
os.environ.setdefault("WANDB_SILENT", "true")

import numpy as np
import torch
import wandb
import h5py
import dataclasses
from tqdm import tqdm
from loguru import logger
from copy import deepcopy
from pathlib import Path
from typing import List, Tuple, Optional, Dict

from agents.utils import TruncatedNormal, SquashedNormal
from rewards import RewardFunctionConstructor


class AbstractAgent(torch.nn.Module, metaclass=abc.ABCMeta):
    """Abstract base class for all agents."""

    def __init__(
        self,
        observation_length: int,
        action_length: int,
        name: str,
    ):
        super().__init__()
        self._observation_dimension = observation_length
        self._action_dimension = action_length
        self._name = name

    @property
    def observation_length(self) -> int:
        """Length of observation space used as input to agent."""
        return self._observation_dimension

    @property
    def action_length(self) -> int:
        """Length of action space used as input to agent."""
        return self._action_dimension

    @property
    def name(self) -> str:
        """
        Agent name.
        """
        return self._name

    @abc.abstractmethod
    def act(self, *args, **kwargs) -> torch.Tensor:
        """
        Returns an action for a given input.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def update(self, *args, **kwargs) -> Dict:
        """
        Updates parameters of model.
        """
        raise NotImplementedError

    def save(self, dir_path: Path) -> Path:
        """
        Saves a copy of the model in a format that can be loaded by load
        """
        dir_path.mkdir(exist_ok=True)
        save_path = dir_path / Path(str(self._name) + ".pickle")
        torch.save(self, save_path)

        return save_path

    @abc.abstractmethod
    def load(self, filepath: Path):
        pass


class AbstractMLP(torch.nn.Module, metaclass=abc.ABCMeta):
    """Abstract base class for all feedforward networks."""

    def __init__(
        self,
        input_dimension: int,
        output_dimension: int,
        hidden_dimension: int,
        hidden_layers: int,
        activation: str,
        device: torch.device,
        preprocessor: bool = False,
        layernorm: bool = False,
    ):
        self._input_dimension = input_dimension
        self._output_dimension = output_dimension
        self._hidden_dimension = hidden_dimension
        self._hidden_layers = hidden_layers
        self._activation = activation
        self.device = device
        self._preprocessor = preprocessor
        self._layernorm = layernorm

        super().__init__()
        self.trunk = self._build()

    def _build(self) -> torch.nn.Sequential:
        """
        Creates MLP trunk.
        """
        if self.hidden_layers == 0:
            function = [torch.nn.Linear(self.input_dimension, self.output_dimension)]
        else:
            # first layer
            # ICLR paper uses layer norm and tanh for first layer of every network
            if self._layernorm:
                function = [
                    torch.nn.Linear(self.input_dimension, self.hidden_dimension),
                    torch.nn.LayerNorm(self.hidden_dimension),
                    torch.nn.Tanh(),
                ]
            else:
                function = [
                    torch.nn.Linear(self.input_dimension, self.hidden_dimension),
                    self.activation,
                ]

            # hidden layers
            for _ in range(self.hidden_layers - 1):
                function += [
                    torch.nn.Linear(self.hidden_dimension, self.hidden_dimension),
                    self.activation,
                ]

            # last layer
            function.append(
                torch.nn.Linear(self.hidden_dimension, self.output_dimension)
            )

        # add non-linearity to last layer for preprocessor
        if self.preprocessor:
            function.append(self.activation)

        trunk = torch.nn.Sequential(*function).to(self.device)

        return trunk

    @property
    def input_dimension(self) -> int:
        return self._input_dimension

    @property
    def output_dimension(self) -> int:
        return self._output_dimension

    @property
    def hidden_dimension(self) -> int:
        return self._hidden_dimension

    @property
    def hidden_layers(self) -> int:
        return self._hidden_layers

    @property
    def activation(self) -> torch.nn:
        if self._activation == "relu":
            return torch.nn.ReLU()
        else:
            raise NotImplementedError(f"{self._activation} not implemented.")

    @property
    def preprocessor(self) -> bool:
        return self._preprocessor


class AbstractCritic(AbstractMLP, metaclass=abc.ABCMeta):
    """Abstract critic class."""

    def __init__(
        self,
        observation_length: int,
        action_length: int,
        hidden_dimension: int,
        hidden_layers: int,
        activation: str,
        device: torch.device,
        layernorm: bool = False,
    ):
        self._observation_length = observation_length
        self._action_length = action_length
        self._hidden_dimension = hidden_dimension
        self._hidden_layers = hidden_layers
        super().__init__(
            input_dimension=observation_length + action_length,
            output_dimension=int(1),
            hidden_dimension=hidden_dimension,
            hidden_layers=hidden_layers,
            activation=activation,
            device=device,
            preprocessor=False,
            layernorm=layernorm,
        )

    def forward(self, observation_action: torch.Tensor) -> torch.Tensor:
        """
        Passes observation_action pair through network to predict q value
        Args:
            observation_action: tensor of shape
                                        [batch_dim, observation_length + action_length]

        Returns:
            q: q value tensor of shape [batch_dim, 1]
        """
        q = self.trunk(observation_action)  # pylint: disable=E1102

        return q


class DoubleQCritic(torch.nn.Module):
    """Critic network employing double Q learning."""

    def __init__(
        self,
        observation_length: int,
        action_length: int,
        hidden_dimension: int,
        hidden_layers: int,
        activation: str,
        device: torch.device,
        layernorm: bool = False,
    ):
        super().__init__()

        self.Q1 = AbstractCritic(
            observation_length=observation_length,
            action_length=action_length,
            hidden_dimension=hidden_dimension,
            hidden_layers=hidden_layers,
            activation=activation,
            device=device,
            layernorm=layernorm,
        )
        self.Q2 = AbstractCritic(
            observation_length=observation_length,
            action_length=action_length,
            hidden_dimension=hidden_dimension,
            hidden_layers=hidden_layers,
            activation=activation,
            device=device,
            layernorm=layernorm,
        )
        self.outputs = {}

    def forward(
        self, observation: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Passes obs-action pair through q functions.
        Args:
            observation: tensor of shape [batch_dimension, observation_length]
            action: tensor of shape [batch_dimension, action_length]

        Returns:
            q1: q value from first q function
            q2: q value from second q function
        """
        assert observation.size(0) == action.size(0)

        observation_action = torch.cat([observation, action], dim=-1)
        q1 = self.Q1.forward(observation_action)
        q2 = self.Q2.forward(observation_action)

        self.outputs["q1"] = q1
        self.outputs["q2"] = q2

        return q1, q2


class VCritic(torch.nn.Module):
    """
    State value function.
    """

    def __init__(
        self,
        observation_length: int,
        hidden_dimension: int,
        hidden_layers: int,
        activation: str,
        device: torch.device,
        layernorm: bool = False,
    ):
        super().__init__()

        self.V = AbstractCritic(
            observation_length=observation_length,
            action_length=0,
            hidden_dimension=hidden_dimension,
            hidden_layers=hidden_layers,
            activation=activation,
            device=device,
            layernorm=layernorm,
        )
        self.outputs = {}

    def forward(self, observation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Passes obs-action pair through q functions.
        Args:
            observation: tensor of shape [batch_dimension, observation_length]
        Returns:
            v1: value from first v function
        """

        v = self.V.forward(observation)

        self.outputs["v"] = v

        return v


class DoubleVCritic(torch.nn.Module):
    """
    Double state value function.
    """

    def __init__(
        self,
        observation_length: int,
        hidden_dimension: int,
        hidden_layers: int,
        activation: str,
        device: torch.device,
        layernorm: bool = False,
    ):
        super().__init__()

        self.V1 = VCritic(
            observation_length=observation_length,
            hidden_dimension=hidden_dimension,
            hidden_layers=hidden_layers,
            activation=activation,
            device=device,
            layernorm=layernorm,
        )
        self.V2 = VCritic(
            observation_length=observation_length,
            hidden_dimension=hidden_dimension,
            hidden_layers=hidden_layers,
            activation=activation,
            device=device,
            layernorm=layernorm,
        )
        self.outputs = {}

    def forward(self, observation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Passes obs-action pair through q functions.
        Args:
            observation: tensor of shape [batch_dimension, observation_length]
        Returns:
            v1: value from first v function
        """

        v1 = self.V1.forward(observation)
        v2 = self.V2.forward(observation)

        self.outputs["v1"] = v1
        self.outputs["v2"] = v2

        return v1, v2


class AbstractActor(AbstractMLP, metaclass=abc.ABCMeta):
    """Abstract actor that selects action given input."""

    def __init__(
        self,
        observation_length: int,
        action_length: int,
        hidden_dimension: int,
        hidden_layers: int,
        activation: str,
        device: torch.device,
    ):
        super().__init__(
            input_dimension=observation_length,
            output_dimension=action_length,
            hidden_dimension=hidden_dimension,
            hidden_layers=hidden_layers,
            activation=activation,
            device=device,
            layernorm=True,
        )

    def forward(
        self, observation: torch.Tensor, std: float
    ) -> torch.distributions.Distribution:
        """
        Passes input through network to predict action
        Args:
            observation: obs tensor of shape [batch_dim, input_length]
            std: standard deviation of action distribution
        Returns:
            action: action tensor of shape [batch_dim, action_length]
        """
        if observation.shape[-1] != self.input_dimension:
            raise ValueError(
                f"Input shape {observation.shape} does not "
                f"match input dimension {self.input_dimension}"
            )

        mu = self.trunk(observation)  # pylint: disable=E1102
        mu = torch.tanh(mu)
        std = torch.ones_like(mu) * std

        dist = TruncatedNormal(mu, std)

        return dist


class AbstractGaussianActor(AbstractMLP, metaclass=abc.ABCMeta):
    """Abstract gaussian actor that selects action given input."""

    def __init__(
        self,
        observation_length: int,
        action_length: int,
        hidden_dimension: int,
        hidden_layers: int,
        activation: str,
        device: torch.device,
        log_std_bounds: Tuple[float] = (-5.0, 2.0),
    ):

        self.log_std_min = log_std_bounds[0]
        self.log_std_max = log_std_bounds[1]

        super().__init__(
            input_dimension=observation_length,
            output_dimension=action_length * 2,
            hidden_dimension=hidden_dimension,
            hidden_layers=hidden_layers,
            activation=activation,
            device=device,
            layernorm=False,
        )

    def forward(self, observation: torch.Tensor):
        """
        Takes observation and returns squashed normal distribution over action space.
        Args:
            observation: tensor of shape [batch_dim, observation_length]

        Returns:
            dist: SquashedNormal (multivariate Gaussian) dist over action space.

        """
        mu, log_std = self.trunk(observation).chunk(2, dim=-1)  # pylint: disable=E1102
        # output = self.trunk(observation)

        log_std = torch.tanh(log_std)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
            log_std + 1
        )
        std = log_std.exp()
        dist = SquashedNormal(mu, std)

        return dist


class AbstractLogger(metaclass=abc.ABCMeta):
    """
    Abstract class for collecting metrics from training
    / eval runs.
    """

    def __init__(
        self, agent_config: Dict, use_wandb: bool = False, wandb_tags: List[str] = None
    ):
        self._agent_config = agent_config
        self.metrics = {}  # overwritten in concrete class

        if use_wandb:
            wandb.init(
                config=agent_config,
                tags=wandb_tags,
                reinit=True,
                settings=wandb.Settings(console="off", _disable_stats=True, silent=True),
            )

    def log(self, metrics: Dict[str, float]):
        """Adds metrics to logger."""

        for key, value in metrics.items():
            try:
                self.metrics[key].append(value)
            except KeyError:
                raise KeyError(  # pylint: disable=W0707
                    f"Metric {key} not in metrics dictionary."
                )  # pylint: disable=W0707

        if wandb.run is not None:
            wandb.log(metrics)


@dataclasses.dataclass
class Batch:
    """
    Dataclass for batches of offline data.

    Args:
        observations: observations from current step in trajectory
        next_observations: observations from next step in trajectory
        other_observations: observations from anywhere in the dataset
        future_observations: observations from an arbitrary *future* step in trajectory
        discounts: future state discounts
        actions: actions from current step in trajectory
        rewards: rewards from transition
        not_dones: not done flags from transition
        physics: dm_control physics parameters
        goals: goal at current step in trajectory
        next_goals: goal at current step in trajectory
        future_goals: goals from an arbitrary *future* step in trajectory
        gciql_goals: goals for GC-IQL
    """

    observations: torch.Tensor
    next_observations: torch.Tensor
    discounts: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    not_dones: torch.Tensor
    other_observations: Optional[torch.Tensor] = None
    future_observations: Optional[torch.Tensor] = None
    physics: Optional[torch.Tensor] = None
    timesteps: Optional[torch.Tensor] = None
    goals: Optional[torch.Tensor] = None
    next_goals: Optional[torch.Tensor] = None
    future_goals: Optional[torch.Tensor] = None
    gciql_goals: Optional[torch.Tensor] = None


class AbstractReplayBuffer(metaclass=abc.ABCMeta):
    """
    Abstract replay buffer class for storing
    transitions from an environment.
    """

    def __init__(self, device: torch.device):
        self.device = device

    @abc.abstractmethod
    def add(self, *args, **kwargs):
        raise NotImplementedError

    @abc.abstractmethod
    def sample(self, batch_size: int) -> Dict:
        raise NotImplementedError


class AbstractOnlineReplayBuffer(AbstractReplayBuffer, metaclass=abc.ABCMeta):
    """Abstract buffer for online RL algorithms."""

    def __init__(
        self,
        capacity: int,
        observation_length: int,
        action_length: int,
        device: torch.device,
    ):
        super().__init__(device=device)
        self.observations = NotImplementedError("observations array not defined.")
        self.next_observations = NotImplementedError(
            "next_observations array not defined."
        )
        self.actions = NotImplementedError("actions array not defined.")
        self.rewards = NotImplementedError("rewards array not defined.")
        self.dones = NotImplementedError("dones array not defined.")
        self.current_memory_index = NotImplementedError(
            "current memory index not defined."
        )
        self.full_memory = NotImplementedError("full memory flag not implemented.")

        # properties
        self._capacity = capacity
        self._observation_length = observation_length
        self._action_length = action_length

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def observation_length(self) -> int:
        return self._observation_length

    @property
    def action_length(self) -> int:
        return self._action_length


class AbstractOfflineReplayBuffer(AbstractReplayBuffer, metaclass=abc.ABCMeta):
    """
    Abstract replay buffer class for storing
    transitions from an environment.
    """

    def __init__(self, device: torch.device, transitions: int):
        super().__init__(device)

        self._transitions = transitions
        self.storage = NotImplementedError("Storage not implemented in base class.")

    @abc.abstractmethod
    def load_offline_dataset(
        self,
        *args,
        **kwargs,
    ) -> None:
        raise NotImplementedError

    @property
    def transitions(self) -> int:
        """Number of transitions to sample into buffer from dataset."""
        return self._transitions


class OfflineReplayBuffer(AbstractOfflineReplayBuffer):
    """Forward backward replay buffer."""

    def __init__(
        self,
        reward_constructor: RewardFunctionConstructor,
        dataset_path: Path,
        discount: float,
        device: torch.device,
        task: str,
        relabel: bool = True,
        transitions: int = None,
        action_condition: dict = None,
        future: float = 0.99,
        p_random_goal: float = 0.3,
        p_traj_goal: float = 0.5,
        p_currgoal_goal: float = 0.2,
        storage_device: torch.device = None,
    ):
        super().__init__(device=device, transitions=transitions)

        self._discount = discount
        self._p_random_goal = p_random_goal
        self._p_traj_goal = p_traj_goal
        self._p_currgoal_goal = p_currgoal_goal
        self._future = future
        self._reward_constructor = reward_constructor
        self._task = task
        self._relabel = relabel
        self._action_condition = action_condition
        # Where the (potentially huge) offline dataset lives. Defaults to CPU
        # since the full dataset may not fit in GPU memory; pass
        # storage_device=device to keep it on GPU instead and skip the
        # per-sample() host<->device copy (see FBReplayBuffer/main_exorl.py's
        # --replay_buffer_device).
        self.storage_device = (
            storage_device if storage_device is not None else torch.device("cpu")
        )
        self.storage = {}

        # A zero transition budget is online-from-scratch mode.  Leave the
        # buffer empty; the workspace collects seed episodes before its first
        # training update.  This also means dataset_path need not exist.
        if transitions == 0:
            logger.info("Starting with an empty replay buffer (online-from-scratch mode).")
        else:
            self.load_offline_dataset(
                reward_constructor=reward_constructor,
                dataset_path=dataset_path,
                relabel=relabel,
                task=task,
                action_condition=action_condition,
            )

    def load_offline_dataset(
        self,
        reward_constructor: RewardFunctionConstructor,
        dataset_path: Path,
        relabel: bool = True,
        task: str = None,
        action_condition: dict = None,
    ) -> None:
        """
        Load the offline dataset into the replay buffer.
        Args:
            reward_constructor: DMC environments (used for relabeling)
            dataset_path: path to the dataset
            relabel: whether to relabel the dataset
            task: task for reward relabeling
            action_condition: dict (action index: action value), we assume the
                            action index must always be higher than action value
        Returns:
            None
        """

        # Keep the archive lazy: never materialize all episodes or concatenate
        # the full dataset just to retain a small transition subset.
        with np.load(dataset_path, allow_pickle=True) as episodes:
            keys = list(episodes.files)
            lengths = []
            for key in tqdm(keys, desc="Indexing offline episodes"):
                episode = episodes[key].item()
                lengths.append(len(episode["observation"]) - 1)
            if not lengths or sum(lengths) == 0:
                raise ValueError("Offline dataset contains no transitions")
            del episode
            offsets = np.concatenate(([0], np.cumsum(lengths)))
            dataset_length = int(offsets[-1])
            count = dataset_length if self.transitions is None else self.transitions
            logger.info(
                f"Sampling {count} transitions from dataset of length {dataset_length}"
            )
            rng = np.random.default_rng(42)
            sample_indices = rng.choice(dataset_length, count, replace=False)
            # Only sampled future observations need random-goal replacements.
            # A subset of a random permutation is a sample without replacement.
            replace_goal = torch.rand(count).numpy() < self._p_random_goal
            replacement_rows = np.flatnonzero(replace_goal)
            random_indices = rng.choice(
                dataset_length, len(replacement_rows), replace=False
            )
            sample_order = np.argsort(sample_indices)
            sorted_samples = sample_indices[sample_order]
            random_order = np.argsort(random_indices)
            sorted_random = random_indices[random_order]
            storage = {}

            def store(name, rows, values):
                if name not in storage:
                    if name == "physics":
                        storage[name] = np.empty((count, *values.shape[1:]), dtype=values.dtype)
                    else:
                        dtype = torch.long if name == "timesteps" else torch.float32
                        storage[name] = torch.empty((count, *values.shape[1:]), dtype=dtype)
                if name == "physics":
                    storage[name][rows] = values
                else:
                    storage[name][rows] = torch.as_tensor(values, dtype=storage[name].dtype)

            for index, key in enumerate(tqdm(keys, desc="Loading sampled episodes")):
                lo, hi = offsets[index:index + 2]
                left, right = np.searchsorted(sorted_samples, [lo, hi])
                rows = sample_order[left:right]
                local = sample_indices[rows] - lo
                rleft, rright = np.searchsorted(sorted_random, [lo, hi])
                random_rows = replacement_rows[random_order[rleft:rright]]
                if not len(rows) and not len(random_rows):
                    continue
                episode = episodes[key].item()
                obs = episode["observation"]
                if len(rows):
                    if relabel:
                        episode = self._relabel_episode(reward_constructor, episode, task)
                    length = lengths[index]
                    # Generate episode-length index vectors, not dataset-length
                    # observation/goal tensors. Preserve within-episode goals.
                    future = np.clip(
                        np.arange(length) + np.random.geometric(
                            p=1 - self._future, size=length
                        ), 0, length - 1
                    )
                    random = np.random.randint(0, length, length)
                    probs = np.random.random(length)
                    goals = np.where(
                        probs < self._p_traj_goal, future,
                        np.where(probs < self._p_traj_goal + self._p_random_goal,
                                 random, np.arange(length))
                    )
                    store("observations", rows, obs[local])
                    store("next_observations", rows, obs[local + 1])
                    store("actions", rows, episode["action"][local + 1])
                    store("rewards", rows, episode["reward"][local + 1])
                    store("discounts", rows, episode["discount"][local + 1] * self._discount)
                    store("physics", rows, episode["physics"][local])
                    store("timesteps", rows, local)
                    # Terminal flags must use the same transition alignment.
                    not_done = np.ones_like(episode["reward"][1:], dtype=np.float32)
                    not_done[-1] = 0
                    store("not_dones", rows, not_done[local])
                    store("future_goals", rows, obs[future[local]])
                    store("gciql_goals", rows, obs[goals[local]])
                    keep = ~replace_goal[rows]
                    store("future_observations", rows[keep], obs[future[local[keep]]])
                if len(random_rows):
                    local_random = sorted_random[rleft:rright] - lo
                    store("future_observations", random_rows, obs[local_random])
                del episode, obs

        self.storage = storage
        if action_condition is not None:
            for key, value in action_condition.items():
                keep = torch.where(self.storage["actions"][:, key] > value)[0]
                for field, values in self.storage.items():
                    self.storage[field] = values[keep.numpy() if isinstance(values, np.ndarray) else keep]
                break
        for key, value in self.storage.items():
            if isinstance(value, torch.Tensor):
                self.storage[key] = value.to(self.storage_device)

    def add_episode(self, episode: Dict[str, np.ndarray]) -> int:
        """
        Add a newly collected episode to the replay buffer using the same
        episode-level schema as the offline dataset.
        """

        episode = deepcopy(episode)
        if self._relabel:
            episode = self._relabel_episode(
                reward_constructor=self._reward_constructor,
                episode=episode,
                task=self._task,
            )

        observations = torch.as_tensor(
            episode["observation"][:-1],
            dtype=torch.float32,
        )
        if observations.shape[0] == 0:
            return 0

        actions = torch.as_tensor(
            episode["action"][1:],
            dtype=torch.float32,
        )
        rewards = torch.as_tensor(
            episode["reward"][1:],
            dtype=torch.float32,
        )
        next_observations = torch.as_tensor(
            episode["observation"][1:],
            dtype=torch.float32,
        )
        discounts = torch.as_tensor(
            episode["discount"][1:] * self._discount,
            dtype=torch.float32,
        )
        physics = np.asarray(episode["physics"][:-1])
        timesteps = torch.arange(observations.shape[0], dtype=torch.long)
        not_dones = torch.ones((observations.shape[0], 1), dtype=torch.float32)
        not_dones[-1] = 0.0

        if "rewards" in self.storage and rewards.shape[-1] != self.storage["rewards"].shape[-1]:
            target_dim = self.storage["rewards"].shape[-1]
            if target_dim == len(self._reward_constructor.task_names):
                reward_physics = np.asarray(episode["physics"][1:])
                task_rewards = []
                env = self._reward_constructor._env
                for state in reward_physics:
                    with env.physics.reset_context():
                        env.physics.set_state(state)
                    task_rewards.append(self._reward_constructor(env.physics))
                rewards = torch.as_tensor(np.asarray(task_rewards), dtype=torch.float32)
            elif rewards.shape[-1] == 1:
                rewards = rewards.expand(-1, target_dim).clone()
            else:
                rewards = rewards[:, :target_dim]

        if "discounts" in self.storage and discounts.shape[-1] != self.storage["discounts"].shape[-1]:
            target_dim = self.storage["discounts"].shape[-1]
            discounts = discounts.expand(-1, target_dim).clone()

        if "not_dones" in self.storage and not_dones.shape[-1] != self.storage["not_dones"].shape[-1]:
            target_dim = self.storage["not_dones"].shape[-1]
            not_dones = not_dones.expand(-1, target_dim).clone()

        future_idxs = np.arange(observations.shape[0]) + np.random.geometric(
            p=(1 - self._future), size=observations.shape[0]
        )
        future_idxs = np.clip(future_idxs, 0, observations.shape[0] - 1)
        future_observations = torch.as_tensor(
            episode["observation"][:-1][future_idxs],
            dtype=torch.float32,
        )
        future_goals = torch.as_tensor(
            episode["observation"][:-1][future_idxs],
            dtype=torch.float32,
        )

        random_goal_idxs = np.random.randint(0, observations.shape[0], observations.shape[0])
        current_goal_idxs = np.arange(observations.shape[0])
        probs = np.random.random(observations.shape[0])
        gciql_goal_idxs = np.where(
            probs < self._p_traj_goal,
            future_idxs,
            np.where(
                probs < (self._p_traj_goal + self._p_random_goal),
                random_goal_idxs,
                current_goal_idxs,
            ),
        )
        gciql_goals = torch.as_tensor(
            episode["observation"][:-1][gciql_goal_idxs],
            dtype=torch.float32,
        )

        if self._p_random_goal > 0:
            random_observations = observations[torch.randperm(observations.shape[0])]
            future_observations = torch.where(
                (torch.rand(size=(future_observations.shape[0],)) < self._p_random_goal).unsqueeze(-1),
                random_observations,
                future_observations,
            )

        if self._action_condition is not None:
            for key, value in self._action_condition.items():
                keep_indices = (
                    torch.where(actions[:, key] > value)[0].detach().cpu().numpy()
                )
                break

            if len(keep_indices) == 0:
                return 0

            observations = observations[keep_indices]
            actions = actions[keep_indices]
            rewards = rewards[keep_indices]
            next_observations = next_observations[keep_indices]
            discounts = discounts[keep_indices]
            physics = physics[keep_indices]
            timesteps = timesteps[keep_indices]
            not_dones = not_dones[keep_indices]
            future_observations = future_observations[keep_indices]
            future_goals = future_goals[keep_indices]
            gciql_goals = gciql_goals[keep_indices]

        new_storage = {
            "observations": observations.to(self.storage_device),
            "actions": actions.to(self.storage_device),
            "rewards": rewards.to(self.storage_device),
            "next_observations": next_observations.to(self.storage_device),
            "future_observations": future_observations.to(self.storage_device),
            "future_goals": future_goals.to(self.storage_device),
            "gciql_goals": gciql_goals.to(self.storage_device),
            "discounts": discounts.to(self.storage_device),
            "physics": physics,
            "timesteps": timesteps.to(self.storage_device),
            "not_dones": not_dones.to(self.storage_device),
        }

        for key, value in new_storage.items():
            if key not in self.storage:
                self.storage[key] = value
            elif key == "physics":
                self.storage[key] = np.concatenate((self.storage[key], value), axis=0)
            else:
                self.storage[key] = torch.cat((self.storage[key], value), dim=0)

        return int(observations.shape[0])

    def add_episodes(self, episodes: List[Dict[str, np.ndarray]]) -> int:
        """Add multiple collected episodes and return the number of transitions."""

        transitions_added = 0
        for episode in episodes:
            transitions_added += self.add_episode(episode)

        return transitions_added

    @staticmethod
    def _relabel_episode(
        reward_constructor: RewardFunctionConstructor,
        episode: Dict[str, np.ndarray],
        task: str,
    ) -> np.array:
        """
        Takes episode data and relabels rewards w.r.t. the task.
        Args:
            reward_constructor: DMC environments (used for relabeling)
            episode: episode data
            task: task for reward relabeling
        Returns
            episode: the relabeled episode
        """

        env = reward_constructor._env
        task_idx = reward_constructor.task_names.index(task)
        episode = deepcopy(episode)

        rewards = []
        states = episode["physics"]

        # cycle through the states and relabel
        for i in range(states.shape[0]):
            with env.physics.reset_context():
                env.physics.set_state(states[i])
            task_rewards = reward_constructor(env.physics)
            reward = np.full((1,), task_rewards[task_idx], dtype=np.float32)
            rewards.append(reward)

        episode["reward"] = np.array(rewards, dtype=np.float32)

        return episode

    def sample(self, batch_size: int) -> Batch:
        """
        Samples OfflineBatch from the replay buffer.
        Args:
            batch_size: the batch size
        Returns:
            Batch: the batch of transitions
        """

        if len(self.storage) == 0:
            raise RuntimeError("The replay buffer is empty.")

        batch_indices = torch.randint(
            0, len(self.storage["observations"]), (batch_size,)
        )

        return Batch(
            observations=self.storage["observations"][batch_indices].to(
                self.device, non_blocking=True
            ),
            actions=self.storage["actions"][batch_indices].to(
                self.device, non_blocking=True
            ),
            rewards=self.storage["rewards"][batch_indices].to(
                self.device, non_blocking=True
            ),
            next_observations=self.storage["next_observations"][batch_indices].to(
                self.device, non_blocking=True
            ),
            future_observations=self.storage["future_observations"][batch_indices].to(
                self.device, non_blocking=True
            ),
            discounts=self.storage["discounts"][batch_indices].to(
                self.device, non_blocking=True
            ),
            not_dones=self.storage["not_dones"][batch_indices].to(
                self.device, non_blocking=True
            ),
            physics=self.storage["physics"][batch_indices],
            timesteps=self.storage["timesteps"][batch_indices].to(
                self.device, non_blocking=True
            ),
            future_goals=self.storage["future_goals"][batch_indices].to(
                self.device, non_blocking=True
            ),
            gciql_goals=self.storage["gciql_goals"][batch_indices].to(
                self.device, non_blocking=True
            ),
        )

    def add(self, *args, **kwargs):
        pass


class D4RLReplayBuffer(AbstractOfflineReplayBuffer):
    """D4RL replay buffer."""

    def __init__(
        self,
        dataset_path: Path,
        discount: float,
        device: torch.device,
    ):
        super().__init__(device=device, transitions=100000)

        self._discount = discount
        self.storage_device = torch.device("cpu")
        self.storage = {}

        # load dataset on init
        self.load_offline_dataset(dataset_path=dataset_path)

    def load_offline_dataset(self, dataset_path: Path) -> None:

        dataset = {}
        with h5py.File(dataset_path, "r") as dataset_file:
            for k in tqdm(self._get_keys(dataset_file), desc="Loading data into RAM"):
                try:  # first try loading as an array
                    dataset[k] = dataset_file[k][:]
                except ValueError:  # try loading as a scalar
                    dataset[k] = dataset_file[k][()]

        N = dataset["rewards"].shape[0]
        observations = []
        next_observations = []
        goals = []
        next_goals = []
        actions = []
        rewards = []
        not_dones = []
        discounts = []

        # The newer version of the dataset adds an explicit
        # timeouts field. Keep old method for backwards compatability.
        use_timeouts = False
        terminate_on_end = False
        if "timeouts" in dataset:
            use_timeouts = True

        episode_step = 0
        for i in tqdm(range(N - 1), "Configuring dataset"):
            obs = dataset["observations"][i].astype(np.float32)
            next_obs = dataset["observations"][i + 1].astype(np.float32)
            action = dataset["actions"][i].astype(np.float32)
            reward = dataset["rewards"][i].astype(np.float32)
            not_done = bool(~dataset["terminals"][i])

            if use_timeouts:
                final_timestep = dataset["timeouts"][i]
            else:
                final_timestep = episode_step == 1000 - 1
            if (not terminate_on_end) and final_timestep:
                # Skip this transition and don't apply terminals on
                # the last step of an episode
                episode_step = 0
                continue
            if ~not_done or final_timestep:
                episode_step = 0

            observations.append(obs)
            next_observations.append(next_obs)
            goals.append(obs)
            next_goals.append(next_obs)
            actions.append(action)
            rewards.append([reward])
            not_dones.append(not_done)
            discounts.append([self._discount])
            episode_step += 1

        # concatenate into storage
        self.storage["observations"] = torch.as_tensor(
            np.array(observations), dtype=torch.float32
        )
        self.storage["actions"] = torch.as_tensor(np.array(actions), dtype=torch.float32)
        self.storage["rewards"] = torch.as_tensor(np.array(rewards), dtype=torch.float32)
        self.storage["next_observations"] = torch.as_tensor(
            np.array(next_observations), dtype=torch.float32
        )
        self.storage["goals"] = torch.as_tensor(np.array(goals), dtype=torch.float32)
        self.storage["next_goals"] = torch.as_tensor(
            np.array(next_goals), dtype=torch.float32
        )
        self.storage["discounts"] = torch.as_tensor(
            np.array(discounts), dtype=torch.float32
        )
        self.storage["not_dones"] = torch.as_tensor(
            np.array(not_dones), dtype=torch.float32
        )

    def sample(self, batch_size: int) -> Batch:
        """
        Samples OfflineBatch from the replay buffer.
        Args:
            batch_size: the batch size
        Returns:
            Batch: the batch of transitions
        """

        if len(self.storage) == 0:
            raise RuntimeError("The replay buffer is empty.")

        batch_indices = torch.randint(
            0, len(self.storage["observations"]), (batch_size,)
        )

        return Batch(
            observations=self.storage["observations"][batch_indices].to(
                self.device, non_blocking=True
            ),
            actions=self.storage["actions"][batch_indices].to(
                self.device, non_blocking=True
            ),
            rewards=self.storage["rewards"][batch_indices].to(
                self.device, non_blocking=True
            ),
            next_observations=self.storage["next_observations"][batch_indices].to(
                self.device, non_blocking=True
            ),
            discounts=self.storage["discounts"][batch_indices].to(
                self.device, non_blocking=True
            ),
            not_dones=self.storage["not_dones"][batch_indices].to(
                self.device, non_blocking=True
            ),
            goals=self.storage["goals"][batch_indices].to(
                self.device, non_blocking=True
            ),
            next_goals=self.storage["next_goals"][batch_indices].to(
                self.device, non_blocking=True
            ),
        )

    def sample_task_inference_transitions(
        self,
        inference_steps: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        """
        Sample transitions from the replay buffer for FB task inference.
        Args:
            inference_steps: number of transitions to sample
        Returns:
            z_inf_goals: dictionary of task inference transitions
                for each environment variant
            z_inf_rewards: dictionary of task inference rewards for each
                environment variant
        """

        if len(self.storage) == 0:
            raise RuntimeError(
                "The replay buffer is empty. Task inference sampling"
                "can only be performed after the replay buffer has been"
                "loaded."
            )

        assert inference_steps <= len(self.storage["observations"])

        # sample transitions from the replay buffer for processing
        batch_indices = torch.randint(
            0, len(self.storage["observations"]), (inference_steps,)
        )

        observations = self.storage["observations"][batch_indices]
        rewards = self.storage["rewards"][batch_indices]

        return observations, rewards

    def _get_keys(self, h5file):
        keys = []

        def visitor(name, item):
            if isinstance(item, h5py.Dataset):
                keys.append(name)

        h5file.visititems(visitor)

        return keys

    def add(self, *args, **kwargs):
        pass


class AbstractWorkspace(metaclass=abc.ABCMeta):
    """
    Abstract workspace for training and evaluating agents
    in an environment.
    """

    def __init__(self, env, reward_functions):
        self.env = env
        self.reward_functions = reward_functions

    @abc.abstractmethod
    def train(self, *args, **kwargs):
        raise NotImplementedError

    @abc.abstractmethod
    def eval(self, *args, **kwargs):
        raise NotImplementedError
