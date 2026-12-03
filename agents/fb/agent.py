"""Module defining the Forward-Backward Agent."""

import logging
import math
from copy import deepcopy
from pathlib import Path
from typing import Tuple, Dict, Optional

import torch
import numpy as np

logger = logging.getLogger(__name__)

from agents.fb.models import ForwardBackwardRepresentation, ActorModel
from agents.base import AbstractAgent, Batch, AbstractGaussianActor
from agents.utils import schedule
from metamotivo.agents.tilt import TiltLatentSelector, weighted_select


class FB(AbstractAgent):
    """Forward-Backward Agent."""

    def __init__(
        self,
        observation_length: int,
        action_length: int,
        preprocessor_hidden_dimension: int,
        preprocessor_output_dimension: int,
        preprocessor_hidden_layers: int,
        preprocessor_activation: str,
        z_dimension: int,
        forward_hidden_dimension: int,
        forward_hidden_layers: int,
        forward_number_of_features: int,
        backward_hidden_dimension: int,
        backward_hidden_layers: int,
        actor_hidden_dimension: int,
        actor_hidden_layers: int,
        forward_activation: str,
        backward_activation: str,
        actor_activation: str,
        actor_learning_rate: float,
        critic_learning_rate: float,
        learning_rate_coefficient: float,
        orthonormalisation_coefficient: float,
        discount: float,
        batch_size: int,
        z_mix_ratio: float,
        gaussian_actor: bool,
        std_dev_clip: float,
        std_dev_schedule: str,
        tau: float,
        learning_steps: int,
        tilt: bool,
        tilt_start_step: int,
        tilting_by_z: bool,
        tilt_beta: float,
        tilt_temperature: float,
        tilt_temperature_start: float,
        tilt_temperature_end: float,
        tilt_candidate_multiplier: int,
        tilt_init_geom_ratio: Optional[float],
        tilt_ridge_alpha: float,
        tilt_ridge_min: float,
        device: torch.device,
        name: str,
        tilt_goal: bool = False,
        tilt_refresh_interval: int = 1,
        tilt_uniform_mix: float = 0.5,
        tilt_linear: bool = False,
        tilt_free_compete: bool = False,
    ):
        super().__init__(
            observation_length=observation_length,
            action_length=action_length,
            name=name,
        )

        self.FB = ForwardBackwardRepresentation(
            observation_length=observation_length,
            action_length=action_length,
            preprocessor_hidden_dimension=preprocessor_hidden_dimension,
            preprocessor_feature_space_dimension=preprocessor_output_dimension,
            preprocessor_hidden_layers=preprocessor_hidden_layers,
            preprocessor_activation=preprocessor_activation,
            number_of_features=forward_number_of_features,
            z_dimension=z_dimension,
            forward_hidden_dimension=forward_hidden_dimension,
            forward_hidden_layers=forward_hidden_layers,
            backward_hidden_dimension=backward_hidden_dimension,
            backward_hidden_layers=backward_hidden_layers,
            forward_activation=forward_activation,
            backward_activation=backward_activation,
            orthonormalisation_coefficient=orthonormalisation_coefficient,
            discount=discount,
            device=device,
        )

        self.actor = ActorModel(
            observation_length=observation_length,
            action_length=action_length,
            preprocessor_hidden_dimension=preprocessor_hidden_dimension,
            preprocessor_feature_space_dimension=preprocessor_output_dimension,
            preprocessor_hidden_layers=preprocessor_hidden_layers,
            preprocessor_activation=preprocessor_activation,
            z_dimension=z_dimension,
            number_of_features=forward_number_of_features,
            actor_hidden_dimension=actor_hidden_dimension,
            actor_hidden_layers=actor_hidden_layers,
            actor_activation=actor_activation,
            gaussian_actor=gaussian_actor,
            std_dev_clip=std_dev_clip,
            device=device,
        )

        self.encoder = torch.nn.Identity()
        self.augmentation = torch.nn.Identity()

        # load weights into target networks
        self.FB.forward_representation_target.load_state_dict(
            self.FB.forward_representation.state_dict()
        )
        self.FB.backward_representation_target.load_state_dict(
            self.FB.backward_representation.state_dict()
        )

        # optimisers
        self.FB_optimizer = torch.optim.Adam(
            [
                {"params": self.FB.forward_representation.parameters()},
                {
                    "params": self.FB.backward_representation.parameters(),
                    "lr": critic_learning_rate * learning_rate_coefficient,
                },
            ],
            lr=critic_learning_rate,
        )
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=actor_learning_rate
        )

        self._device = device
        self.batch_size = batch_size
        self._z_mix_ratio = z_mix_ratio
        self._tau = tau
        self._z_dimension = z_dimension
        self._learning_steps = max(1, learning_steps)
        self.std_dev_schedule = std_dev_schedule
        self.tilt = None
        if tilt:
            self.enable_tilt(
                tilt_beta=tilt_beta,
                tilt_temperature=tilt_temperature,
                tilt_temperature_start=tilt_temperature_start,
                tilt_temperature_end=tilt_temperature_end,
                tilt_candidate_multiplier=tilt_candidate_multiplier,
                tilt_init_geom_ratio=tilt_init_geom_ratio,
                tilt_ridge_alpha=tilt_ridge_alpha,
                tilt_ridge_min=tilt_ridge_min,
                tilt_start_step=tilt_start_step,
                tilting_by_z=tilting_by_z,
                tilt_goal=tilt_goal,
                tilt_refresh_interval=tilt_refresh_interval,
                tilt_uniform_mix=tilt_uniform_mix,
                tilt_linear=tilt_linear,
                tilt_free_compete=tilt_free_compete,
            )
        else:
            self._tilt_temperature_start = tilt_temperature_start
            self._tilt_temperature_end = tilt_temperature_end
            self._tilting_by_z = tilting_by_z
            self._tilt_ridge_alpha = tilt_ridge_alpha
            self._tilt_ridge_min = tilt_ridge_min
            self._tilt_start_step = tilt_start_step
            self._tilt_goal = tilt_goal
            self._tilt_refresh_interval = max(1, tilt_refresh_interval)
            self._tilt_free_compete = tilt_free_compete

    def enable_tilt(
        self,
        tilt_beta: float,
        tilt_temperature: float,
        tilt_temperature_start: float,
        tilt_temperature_end: float,
        tilt_candidate_multiplier: int,
        tilt_init_geom_ratio: Optional[float],
        tilt_ridge_alpha: float,
        tilt_ridge_min: float,
        tilt_start_step: int = 0,
        tilting_by_z: bool = False,
        tilt_goal: bool = False,
        tilt_refresh_interval: int = 1,
        tilt_uniform_mix: float = 0.5,
        tilt_linear: bool = False,
        tilt_free_compete: bool = False,
    ) -> None:
        """(Re)builds self.tilt from scratch. Safe to call after __init__ (e.g.
        BTD Phase 2, where tilt should score candidates against the
        reinitialized/retrained F rather than Phase 1's) -- previous tilt
        state (Gram, feat_ms, cached candidate pool) is discarded."""
        self._tilt_temperature_start = tilt_temperature_start
        self._tilt_temperature_end = tilt_temperature_end
        self._tilting_by_z = tilting_by_z
        self._tilt_ridge_alpha = tilt_ridge_alpha
        self._tilt_ridge_min = tilt_ridge_min
        self._tilt_start_step = tilt_start_step
        self._tilt_goal = tilt_goal
        self._tilt_refresh_interval = max(1, tilt_refresh_interval)
        self._tilt_free_compete = tilt_free_compete

        # Snapshot/restore RNG state around tilt's own draws so building it
        # has zero effect on the shared torch/cuda RNG stream -- otherwise
        # everything sampled downstream (replay buffer, z-inference, ...)
        # silently depends on whether tilt is enabled.
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        self.tilt = TiltLatentSelector(
            z=self.sample_z(size=self.batch_size),
            beta=tilt_beta,
            temperature=tilt_temperature,
            candidate_multiplier=tilt_candidate_multiplier,
            init_geom_ratio=tilt_init_geom_ratio,
            uniform_mix=tilt_uniform_mix,
            linear=tilt_linear,
        )
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)

    def _tilt_temperature(self, step: int) -> float:
        progress = min(max(step, 0) / self._learning_steps, 1.0)
        return self._tilt_temperature_start + progress * (
            self._tilt_temperature_end - self._tilt_temperature_start
        )

    @torch.no_grad()
    def act(
        self,
        observation: Dict[str, np.ndarray],
        task: np.array,
        step: int,
        sample: bool = False,
    ) -> Tuple[np.array, float]:
        """
        Used at test time to perform zero-shot rollouts.
        Takes observation array from environment, encodes, and selects
        action from actor.
        Args:
            observation: observation array of shape [observation_length]
            task: task array of shape [z_dimension]
            step: current step in env
            sample: whether to sample action from actor distribution
        Returns:
            action: action array of shape [action_length]
            std_dev: current actor standard deviation
        """

        observation = torch.as_tensor(
            observation, dtype=torch.float32, device=self._device
        ).unsqueeze(0)
        h = self.encoder(observation)
        z = torch.as_tensor(task, dtype=torch.float32, device=self._device).unsqueeze(0)

        # get action from actor
        std_dev = schedule(self.std_dev_schedule, step)
        action, _ = self.actor(h, z, std_dev, sample=sample)

        return action.detach().cpu().numpy()[0], std_dev

    def update(self, batch: Batch, step: int) -> Dict[str, float]:
        """
        Updates agent's networks given a batch_size sample from the replay buffer.
        Args:
            batch: memory buffer containing transitions
            step: no. of steps taken in the environment
        Returns:
            metrics: dictionary of metrics for logging
        """

        perm = torch.randperm(self.batch_size)
        backward_input = batch.observations[perm]
        mix_indices = np.where(
            np.random.rand(self.batch_size) < self._z_mix_ratio
        )[0]
        sphere_count = self.batch_size - len(mix_indices)
        sphere_features = None
        if self.tilt is not None:
            self.tilt.temperature = self._tilt_temperature(step)
        score_this_step = self._tilt_score_this_step(step)
        # Scoring (and thus the Gram/feat_ms update below) runs from step 0
        # regardless of tilt_start_step, so the Gram is already warmed up by
        # the time tilt_start_step is reached instead of starting its EMA
        # from identity right when selection turns on. Only the resulting
        # z SELECTION is gated on _tilt_active -- sample_mixed_z falls back to
        # plain sample_z pre-activation, so the pool built here is simply
        # unused (but not wasted) until then.
        tilt_rows, tilt_timesteps = batch.observations, batch.timesteps
        if self._tilt_td_mode():
            # TD mode scores candidates on this batch's transitions, so the
            # "rows" handed to the selector are transition indices, sampled
            # uniformly (all-zero timesteps make the geometric weights flat).
            self._tilt_td_batch = (batch.observations, batch.actions,
                                   batch.next_observations, batch.discounts)
            tilt_rows = torch.arange(self.batch_size, device=batch.observations.device)
            tilt_timesteps = torch.zeros_like(tilt_rows)
        if self.tilt is not None and sphere_count > 0:
            if score_this_step:
                _, sphere_features = self.tilt.refresh(
                    init_features=tilt_rows,
                    init_timesteps=tilt_timesteps,
                    sample_z=lambda size: self.sample_z(size=size),
                    score_fn=lambda rows, z_candidates: self._tilt_score_rows(
                        rows=rows,
                        z=z_candidates,
                        step=step,
                    ),
                    score_from_features_fn=self.score_from_features,
                    update_gram=False,
                    return_features=True,
                    num_samples=sphere_count,
                )
            elif self._tilt_active(step):
                # Cheap path: no new forward passes -- re-select from the last
                # refresh()'s cached candidate pool at the current temperature
                # (see TiltLatentSelector.resample). Only meaningful once
                # active, since the pool is otherwise unused pre-activation.
                self.tilt.resample(n=sphere_count)
        zs, goal_features, goal_fraction = self.sample_mixed_z(
            train_goal=backward_input,
            init_observations=tilt_rows,
            init_timesteps=tilt_timesteps,
            step=step,
            return_goal_features=True,
            mix_indices=mix_indices,
            score=score_this_step,
        )
        # Free competition: z_mix_ratio above only decided how much of the
        # sphere/goal candidate pools feed into the Gram (goal_fraction
        # weighting, untouched). Here it's overridden for the actual zs USED
        # this step -- sphere and goal candidates are pooled and reselected
        # jointly by score, so whichever pool has the higher leverage wins
        # more of the batch instead of the fixed z_mix_ratio split.
        if (
            self.tilt is not None
            and self._tilt_free_compete
            and self._tilt_active(step)
            and self.tilt._candidate_z is not None
            and self.tilt.goal_candidate_z is not None
        ):
            zs = self._tilt_free_compete_select()
        if sphere_features is not None:
            gram_batches = [(sphere_features, 1.0 - goal_fraction)]
            if goal_features is not None:
                gram_batches.append((goal_features, goal_fraction))
            self.tilt.update_gram(gram_batches)
        actor_zs = zs.clone().requires_grad_(True)
        actor_observations = batch.observations.clone().requires_grad_(True)
        if getattr(self, "_tilt_actor_only", False) and self._tilt_active(step):
            zs = self.sample_mixed_z(train_goal=backward_input, use_tilt=False)

        # update forward and backward models
        fb_metrics = self.update_fb(
            observations=batch.observations,
            next_observations=batch.next_observations,
            actions=batch.actions,
            discounts=batch.discounts,
            zs=zs,
            step=step,
        )

        # update actor
        actor_metrics = self.update_actor(
            observation=actor_observations, z=actor_zs, step=step
        )

        # update target networks for forwards and backwards models
        self.soft_update_params(
            network=self.FB.forward_representation,
            target_network=self.FB.forward_representation_target,
            tau=self._tau,
        )
        self.soft_update_params(
            network=self.FB.backward_representation,
            target_network=self.FB.backward_representation_target,
            tau=self._tau,
        )

        metrics = {
            **fb_metrics,
            **actor_metrics,
        }

        return metrics

    def _tilt_active(self, step: int) -> bool:
        return self.tilt is not None and step >= self._tilt_start_step

    @torch.no_grad()
    def _tilt_free_compete_select(self) -> torch.Tensor:
        """Pool the sphere and goal candidate pools (same shared Gram/score
        scale, so directly comparable) and jointly weighted_select batch_size
        z's from the union -- whichever pool actually carries more leverage
        wins more of the batch, instead of the fixed z_mix_ratio split used
        for the Gram's own bookkeeping. Requires both caches to be populated
        (checked by the caller)."""
        combined_z = torch.cat([self.tilt._candidate_z, self.tilt.goal_candidate_z], dim=0)
        combined_score = torch.cat(
            [self.tilt._candidate_score, self.tilt.goal_candidate_score], dim=0
        )
        idx, self.tilt.last_prob_min, self.tilt.last_prob_max = weighted_select(
            combined_score, self.tilt.temperature, self.batch_size,
            self.tilt.uniform_mix, self.tilt.linear,
        )
        return combined_z[idx]

    @property
    def tilt_goal(self) -> bool:
        return self._tilt_goal

    def _tilt_score_this_step(self, step: int) -> bool:
        """Whether this step pays for the full oversampled-candidate leverage
        scoring (score_and_features + score_from_features, the ~85% of tilt's
        overhead) and the resulting Gram/feat_ms update. On off steps, z's are
        still leverage-weighted -- just cheaply re-selected (fresh softmax +
        multinomial, no new forward passes) from the LAST scoring step's
        cached candidate pool via TiltLatentSelector.resample(), so the pool
        itself goes stale until the next scoring step but the selection stays
        informed rather than falling back to plain random.

        Runs on this cadence from step 0 regardless of tilt_start_step (not
        gated on _tilt_active) so the Gram/feat_ms EMA is already warmed up by
        the time selection actually turns on, instead of starting from
        identity right at tilt_start_step."""
        if self.tilt is None:
            return False
        return step % self._tilt_refresh_interval == 0

    @torch.no_grad()
    def sample_mixed_z(
        self,
        train_goal: Optional[torch.Tensor] = None,
        init_observations: Optional[torch.Tensor] = None,
        init_timesteps: Optional[torch.Tensor] = None,
        step: Optional[int] = None,
        return_goal_features: bool = False,
        mix_indices: Optional[np.ndarray] = None,
        score: bool = True,
        *,
        use_tilt: bool = True,
    ):
        if mix_indices is None:
            mix_indices = np.where(
                np.random.rand(self.batch_size) < self._z_mix_ratio
            )[0]
        sphere_mask = np.ones(self.batch_size, dtype=bool)
        sphere_mask[mix_indices] = False
        sphere_indices = np.flatnonzero(sphere_mask)

        tilt_active = use_tilt and self._tilt_active(step)
        if not tilt_active:
            zs = self.sample_z(size=self.batch_size)
        else:
            if (
                len(sphere_indices) > 0
                and self.tilt.z.shape[0] != len(sphere_indices)
            ):
                raise ValueError(
                    "Sphere tilt pool size does not match the non-goal batch size."
                )
            zs = torch.empty(
                (self.batch_size, self.tilt.z.shape[-1]),
                device=self.tilt.z.device,
                dtype=self.tilt.z.dtype,
            )
            if len(sphere_indices) > 0:
                zs[sphere_indices] = self.tilt.z

        goal_features = None
        goal_fraction = len(mix_indices) / self.batch_size
        if train_goal is not None:
            if len(mix_indices) > 0:
                # Score the goal-candidate pool (and thus feed the shared
                # Gram, same tilt.gram the sphere pool updates) from step 0 on
                # scoring steps regardless of tilt_active -- mirrors the
                # sphere pool's warm-up decoupling above. Pre-activation the
                # scored selection is discarded in favor of a plain backward-
                # representation z below; only goal_features is kept.
                scored_mix_zs = None
                if use_tilt and self.tilt is not None and score:
                    if init_observations is None or init_timesteps is None:
                        raise ValueError(
                            "Goal Gram update requires initial observations and timesteps."
                        )
                    scored_mix_zs, goal_features = self.sample_goal_z_candidates(
                        train_goal=train_goal,
                        init_observations=init_observations,
                        init_timesteps=init_timesteps,
                        size=len(mix_indices),
                        step=step,
                        tilt_selection=self._tilt_goal,
                        return_features=True,
                        score=True,
                    )
                if tilt_active:
                    if score:
                        mix_zs = scored_mix_zs
                    else:
                        mix_zs = self.sample_goal_z_candidates(
                            train_goal=train_goal,
                            init_observations=init_observations,
                            init_timesteps=init_timesteps,
                            size=len(mix_indices),
                            step=step,
                            tilt_selection=self._tilt_goal,
                            return_features=False,
                            score=False,
                        )
                else:
                    mix_zs = self.FB.backward_representation(
                        train_goal[mix_indices]
                    ).detach()
                    mix_zs = math.sqrt(
                        self._z_dimension
                    ) * torch.nn.functional.normalize(mix_zs, dim=1)
                zs[mix_indices] = mix_zs

        if return_goal_features:
            return zs, goal_features, goal_fraction
        return zs

    @torch.no_grad()
    def sample_goal_z_candidates(
        self,
        train_goal: torch.Tensor,
        init_observations: torch.Tensor,
        init_timesteps: torch.Tensor,
        size: int,
        step: int,
        tilt_selection: bool,
        return_features: bool = False,
        score: bool = True,
    ):
        """Build a goal candidate pool and optionally select from it by tilt score.

        score=False skips the expensive oversampled-candidate leverage scoring
        (score_and_features + score_from_features, ~85% of this call's cost)
        entirely: instead of scoring a fresh pool, cheaply RE-selects (fresh
        softmax+multinomial, no new forward passes) from the last score=True
        call's cached candidate pool (TiltLatentSelector.goal_candidate_z/
        goal_candidate_score) at the current temperature. Falls back to a
        plain random pick from real batch observations if there's no cache yet
        (first tilt-active step) or tilt_selection is off (no scoring signal
        to reuse). Either way returns no features, so the caller's Gram/
        feat_ms update is skipped for this call."""
        if not score:
            if tilt_selection and self.tilt.goal_candidate_z is not None:
                idx, self.tilt.last_prob_min, self.tilt.last_prob_max = weighted_select(
                    self.tilt.goal_candidate_score, self.tilt.temperature, size,
                    self.tilt.uniform_mix, self.tilt.linear,
                )
                z = self.tilt.goal_candidate_z[idx]
            else:
                goal_idx = torch.randint(
                    0, train_goal.shape[0], (size,), device=train_goal.device
                )
                z = self.FB.backward_representation(train_goal[goal_idx]).detach()
                z = math.sqrt(self._z_dimension) * torch.nn.functional.normalize(z, dim=1)
            return (z, None) if return_features else z

        candidate_size = self.tilt.candidate_multiplier * size
        goal_idx = torch.randint(
            0, train_goal.shape[0], (candidate_size,), device=train_goal.device
        )
        goal_candidates = train_goal[goal_idx]
        z_candidates = self.FB.backward_representation(goal_candidates).detach()
        z_candidates = math.sqrt(self._z_dimension) * torch.nn.functional.normalize(
            z_candidates, dim=1
        )

        # Same states_per_candidate averaging as TiltLatentSelector.refresh: score
        # each candidate goal z against several independently sampled states and
        # average the FEATURE (not the raw scores -- see refresh's docstring for
        # why averaging scores directly would be Jensen-inequality-biased), then
        # rescore the averaged feature for the actual selection.
        k = max(1, self.tilt.states_per_candidate)
        z_repeated = z_candidates.repeat_interleave(k, dim=0)
        score_observations = self.tilt.sample_init_features(
            init_features=init_observations,
            init_timesteps=init_timesteps,
            num_samples=candidate_size * k,
        )
        score_repeated, feat_repeated = self._tilt_score_rows(
            rows=score_observations,
            z=z_repeated,
            step=step,
        )
        goal_features = feat_repeated.view(candidate_size, k, -1).mean(dim=1)
        if k == 1:
            candidate_score = score_repeated
        elif self._tilt_td_mode():
            candidate_score = score_repeated.view(candidate_size, k).mean(dim=1)
        else:
            candidate_score = self.score_from_features(goal_features, z_candidates)
        # Cache regardless of tilt_selection (not just when it's on) so the
        # cheap score=False reuse path and free-competition selection (see
        # _tilt_free_compete_select) both have a fresh goal pool to draw on
        # even on calls where this particular selection was random/off.
        self.tilt.goal_candidate_z = z_candidates
        self.tilt.goal_candidate_score = candidate_score
        if tilt_selection:
            selected_idx, self.tilt.last_prob_min, self.tilt.last_prob_max = (
                weighted_select(
                    candidate_score, self.tilt.temperature, size, self.tilt.uniform_mix,
                    self.tilt.linear,
                )
            )
        else:
            selected_idx = torch.randperm(candidate_size, device=train_goal.device)[
                :size
            ]
        selected_z = z_candidates[selected_idx]
        if return_features:
            return selected_z, goal_features
        return selected_z

    @torch.no_grad()
    def score_from_features(
        self,
        features: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        """Leverage score of a given (already computed, possibly averaged over
        several states) feature -- the part of score_and_features that doesn't
        need a fresh actor/FB forward pass, split out so callers that already
        have a feature (e.g. tilt.refresh, scoring an average over several
        states per candidate) don't have to rerun the network to rescore it."""
        if getattr(self.tilt, "score_mode", "leverage") == "norm":
            query = self.tilt.normalized_features(features)
            return query.square().sum(dim=1) / self.tilt.n_eff
        trace_g = torch.trace(self.tilt.gram)
        alpha_lam = self._tilt_ridge_alpha * trace_g.item() / self.tilt.gram.shape[0]
        lam = max(alpha_lam, self._tilt_ridge_min)
        if alpha_lam < self._tilt_ridge_min:
            logger.warning(
                "FB.score_from_features: tilt_ridge_min activated "
                "(alpha_lam=%.4e < ridge_min=%.4e). gram may be degenerate.",
                alpha_lam,
                self._tilt_ridge_min,
            )
        identity = torch.eye(
            features.shape[-1], device=features.device, dtype=features.dtype
        )
        ginv = torch.linalg.pinv(self.tilt.gram + lam * identity)
        # The Gram is built from tilt.normalized_features(features), so the
        # query must go through the same transform to keep the leverage score
        # consistent.
        query = z if self._tilting_by_z else self.tilt.normalized_features(features)
        projected = query @ ginv
        # /n_eff puts the quadratic form back on the classical finite-sample
        # leverage scale (see TiltLatentSelector.n_eff) so temperature is
        # interpretable against an O(1) score instead of a beta-dependent one.
        return torch.sum(projected * query, dim=1) / self.tilt.n_eff

    def _tilt_td_mode(self) -> bool:
        return self.tilt is not None and getattr(self.tilt, "score_mode", "leverage") == "td"

    def _tilt_score_rows(self, rows: torch.Tensor, z: torch.Tensor, step: int):
        """Tilt scorer for the selector: observations for leverage/norm,
        transition indices into self._tilt_td_batch for td."""
        if self._tilt_td_mode():
            return self.td_score_and_features(rows, z, step)
        return self.score_and_features(observations=rows, z=z, step=step)

    @torch.no_grad()
    def td_score_and_features(
        self,
        rows: torch.Tensor,
        z: torch.Tensor,
        step: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Squared TD error of the task value Q_z(s,a) = F(s,a,z)^T z on dataset
        transitions (s,a,s') -- the Bellman residual of the successor measure
        projected on z, i.e. the error of the value the actor optimises.

            delta_i = F_i(s,a,z)^T z - [B(s')^T z + gamma_t * min_j Fbar_j(s',pi(s',z),z)^T z]
            score   = mean_i delta_i^2 over the two online heads.

        B(s')^T z is the implied reward of z when Cov(B) = I, which the
        orthonormality loss enforces. Same networks as the FB loss: online F for
        the prediction, target F/B and min over target heads for the target.
        a' is the actor's mean action (deterministic scoring, like
        score_and_features). The returned feature is the averaged target forward
        embedding at (s', pi(s',z)), so the Gram/diagnostics keep the same
        feature type as leverage scoring at no extra forward pass."""
        observations, actions, next_observations, discounts = (
            tensor[rows] for tensor in self._tilt_td_batch
        )
        std = schedule(self.std_dev_schedule, step)
        next_actions, _ = self.actor(next_observations, z, std, sample=False)
        target_f1, target_f2 = self.FB.forward_representation_target(
            observation=next_observations, z=z, action=next_actions
        )
        reward = (self.FB.backward_representation_target(next_observations) * z).sum(-1)
        target_q = torch.min((target_f1 * z).sum(-1), (target_f2 * z).sum(-1))
        target = reward + discounts.reshape(-1) * target_q
        f1, f2 = self.FB.forward_representation(observations, actions, z)
        score = 0.5 * (((f1 * z).sum(-1) - target).square()
                       + ((f2 * z).sum(-1) - target).square())
        return score, 0.5 * (target_f1 + target_f2)

    @torch.no_grad()
    def score_and_features(
        self,
        observations: torch.Tensor,
        z: torch.Tensor,
        step: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        std = schedule(self.std_dev_schedule, step)
        # Tilt scores should reflect the policy itself, not Monte Carlo noise from
        # a single action draw.  Use the actor distribution's mean action here;
        # stochastic sampling remains unchanged in the actual training updates.
        actions, _ = self.actor(observations, z, std, sample=False)
        target_f1, target_f2 = self.FB.forward_representation_target(
            observation=observations,
            z=z,
            action=actions,
        )
        features = 0.5 * (target_f1 + target_f2)
        score = self.score_from_features(features, z)
        return score, features

    def update_fb(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        next_observations: torch.Tensor,
        discounts: torch.Tensor,
        zs: torch.Tensor,
        step: int,
    ) -> Dict[str, float]:
        """
        Updates the forward-backward representation network.
        Args:
            observations: observation tensor of shape [batch_size, observation_length]
            actions: action tensor of shape [batch_size, action_length]
            next_observations: next observation tensor of
                                shape [batch_size, observation_length]
            discounts: discount tensor of shape [batch_size, 1]
            zs: policy tensor of shape [batch_size, z_dimension]
            step: current training step
        Returns:
            metrics: dictionary of metrics for logging
        """

        total_loss, metrics, _, _, _, _, _, _, _, _ = self._update_fb_inner(
            observations, actions, next_observations, discounts, zs, step
        )

        self.FB_optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        for param in self.FB.parameters():
            if param.grad is not None:
                param.grad.data.clamp_(-1, 1)
        self.FB_optimizer.step()

        return metrics

    def _update_fb_inner(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        next_observations: torch.Tensor,
        discounts: torch.Tensor,
        zs: torch.Tensor,
        step: int,
    ):
        """
        Loss computation common to FB and all child classes. All equation references
        are to the appendix of the FB paper (Touati et. al (2022)).
        The loss contains two components:
            1. Forward-backward representation loss: a Bellman update on the successor
                measure (equation 24, Appendix B)
            2. Orthonormalisation loss: constrains backward function such that the
                measure of state s from state s = 1 (equation 26, Appendix B)
            Note: Q loss (Equation 9) is not implemented.
        Args:
            observations: observation tensor of shape [batch_size, observation_length]
            actions: action tensor of shape [batch_size, action_length]
            next_observations: next observation tensor of
                                shape [batch_size, observation_length]
            discounts: discount tensor of shape [batch_size, 1]
            zs: policy tensor of shape [batch_size, z_dimension]
            step: current training step
        Returns:
            total_loss: total loss for FB
            metrics: dictionary of metrics for logging
            F1: forward embedding no. 1
            F2: forward embedding no. 2
            B_next: backward embedding
            M1_next: successor measure no. 1
            M2_next: successor measure no. 2
            target_B: backward embedding from target network
            off_diagonal: off-diagonal masking array
            actor_std_dev: current actor standard deviation
        """

        with torch.no_grad():
            actor_std_dev = schedule(self.std_dev_schedule, step)
            next_actions, _ = self.actor(
                next_observations, zs, actor_std_dev, sample=True
            )

            target_F1, target_F2 = self.FB.forward_representation_target(
                observation=next_observations, z=zs, action=next_actions
            )
            target_B = self.FB.backward_representation_target(
                observation=next_observations
            )
            target_M1 = torch.einsum(
                "sd, td -> st", target_F1, target_B
            )  # [batch_size, batch_size]
            target_M2 = torch.einsum(
                "sd, td -> st", target_F2, target_B
            )  # [batch_size, batch_size]
            target_M = torch.min(target_M1, target_M2)

        # --- Forward-backward representation loss ---
        F1, F2 = self.FB.forward_representation(observations, actions, zs)
        B_next = self.FB.backward_representation(next_observations)

        M1_next = torch.einsum("sd, td -> st", F1, B_next)
        M2_next = torch.einsum("sd, td -> st", F2, B_next)

        # diagonal/off diagonal method mentioned here:
        # https://github.com/facebookresearch/controllable_agent/issues/4
        I = torch.eye(*M1_next.size(), device=self._device)  # next state = s_{t+1}
        off_diagonal = ~I.bool()  # future states =/= s_{t+1}

        fb_off_diag_loss = 0.5 * sum(
            (M - discounts * target_M)[off_diagonal].pow(2).mean()
            for M in [M1_next, M2_next]
        )

        fb_diag_loss = -sum(M.diag().mean() for M in [M1_next, M2_next])

        fb_loss = fb_diag_loss + fb_off_diag_loss

        # --- orthonormalisation loss ---
        covariance = torch.matmul(B_next, B_next.T)
        ortho_loss_diag = -2 * covariance.diag().mean()
        ortho_loss_off_diag = covariance[off_diagonal].pow(2).mean()
        ortho_loss = self.FB.orthonormalisation_coefficient * (
            ortho_loss_diag + ortho_loss_off_diag
        )

        total_loss = fb_loss + ortho_loss

        metrics = {
            "train/forward_backward_total_loss": total_loss,
            "train/forward_backward_fb_loss": fb_loss,
            "train/forward_backward_fb_diag_loss": fb_diag_loss,
            "train/forward_backward_fb_off_diag_loss": fb_off_diag_loss,
            "train/ortho_diag_loss": ortho_loss_diag,
            "train/ortho_off_diag_loss": ortho_loss_off_diag,
            "train/target_M": target_M.mean().item(),
            "train/M": M1_next.mean().item(),
            "train/F": F1.mean().item(),
            "train/B": B_next.mean().item(),
        }

        return total_loss, metrics, \
               F1, F2, B_next, M1_next, M2_next, target_B, off_diagonal, actor_std_dev

    def reinit_forward_representation(
        self,
        learning_rate: float,
        actor_learning_rate: float = None,
        reinitialize_forward: bool = True,
        reinitialize_actor: bool = True,
    ) -> None:
        """Prepare F and the actor for BTD Phase 2.

        Their Phase-1 weights can be independently reinitialized or kept. New
        optimizers are always created so Phase-2 learning rates and optimizer
        state do not depend on Phase 1. B and its target stay untouched and
        are frozen by the caller.
        """
        if actor_learning_rate is None:
            actor_learning_rate = learning_rate
        modules_to_reset = []
        if reinitialize_forward:
            modules_to_reset.extend(
                (
                    self.FB.forward_representation,
                    self.FB.forward_representation_target,
                )
            )
        if reinitialize_actor:
            modules_to_reset.append(self.actor)
        for module in modules_to_reset:
            for submodule in module.modules():
                if hasattr(submodule, "reset_parameters"):
                    submodule.reset_parameters()
        if reinitialize_forward:
            self.FB.forward_representation_target.load_state_dict(
                self.FB.forward_representation.state_dict()
            )
        self.forward_optimizer = torch.optim.Adam(
            self.FB.forward_representation.parameters(), lr=learning_rate
        )
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=actor_learning_rate
        )

        # TD3 bootstraps through a slowly moving target policy, not the online
        # actor that is being optimized against the current critic.  Phase 1's
        # FB objective does not need an actor target, so create it only when we
        # enter BTD Phase 2.  This also makes old Phase-1 checkpoints (which do
        # not contain actor_target) backward compatible.
        self.actor_target = deepcopy(self.actor)
        self.actor_target.requires_grad_(False)

    def update_critic_btd(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        next_observations: torch.Tensor,
        discounts: torch.Tensor,
        zs: torch.Tensor,
        whitening_matrix: torch.Tensor,
        step: int,
        update_target: bool = True,
    ) -> Dict[str, float]:
        """BTD Phase 2 critic update: an SF-style Bellman residual on F alone,
        bootstrapped off the fixed phi(s) reward instead of a Bellman update
        on the full successor measure against B (Phase 1's fb_loss). Only F
        (reinitialized by reinit_forward_representation) gets gradients here
        -- B stays frozen throughout, used only to compute phi(s).

        update_target gates F's target soft-update, kept in lockstep with the
        actor's delayed update (TD3's policy_freq) by the caller. The target
        actor is updated immediately after that delayed online-actor update in
        update_actor()."""
        with torch.no_grad():
            phi_st = self.FB.backward_representation(observations) @ whitening_matrix.T
            phi_dot_z = torch.einsum("sd, sd -> s", phi_st, zs)

            actor_std_dev = schedule(self.std_dev_schedule, step)
            next_actions, _ = self.actor_target(
                next_observations, zs, actor_std_dev, sample=True
            )
            target_F1, target_F2 = self.FB.forward_representation_target(
                observation=next_observations, z=zs, action=next_actions
            )
            target_Q1 = torch.einsum("sd, sd -> s", target_F1, zs)
            target_Q2 = torch.einsum("sd, sd -> s", target_F2, zs)
            target_Q = torch.min(target_Q1, target_Q2)
            target = phi_dot_z + discounts.squeeze(-1) * target_Q

        F1, F2 = self.FB.forward_representation(
            observation=observations, z=zs, action=actions
        )
        Q1 = torch.einsum("sd, sd -> s", F1, zs)
        Q2 = torch.einsum("sd, sd -> s", F2, zs)
        critic_loss = 0.5 * ((Q1 - target).pow(2).mean() + (Q2 - target).pow(2).mean())

        self.forward_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        for param in self.FB.forward_representation.parameters():
            if param.grad is not None:
                param.grad.data.clamp_(-1, 1)
        self.forward_optimizer.step()

        if update_target:
            self.soft_update_params(
                network=self.FB.forward_representation,
                target_network=self.FB.forward_representation_target,
                tau=self._tau,
            )

        return {
            "train/btd_critic_loss": critic_loss,
            "train/btd_phi_dot_z": phi_dot_z.mean().item(),
            "train/btd_target_Q": target_Q.mean().item(),
            "train/btd_Q": Q1.mean().item(),
        }

    def update_actor(
        self, observation: torch.Tensor, z: torch.Tensor, step: int
    ) -> Dict[str, float]:
        """
        Computes the actor loss.
        Args:
            observation: tensor of shape [batch_size, observation_length]
            z: tensor of shape [batch_size, z_dimension]
            step: current training step
        Returns:
            metrics: dictionary of metrics for logging
        """
        std = schedule(self.std_dev_schedule, step)
        action, action_dist = self.actor(observation, z, std, sample=True)

        # with torch.no_grad():
        F1, F2 = self.FB.forward_representation(
            observation=observation, z=z, action=action
        )

        # get Qs from F and z
        Q1 = torch.einsum("sd, sd -> s", F1, z)
        Q2 = torch.einsum("sd, sd -> s", F2, z)
        Q = torch.min(Q1, Q2)

        # update actor towards action that maximise Q (minimise -Q)
        actor_loss = -Q

        if (
            type(self.actor.actor)  # pylint: disable=unidiomatic-typecheck
            == AbstractGaussianActor
        ):
            # add an entropy regularisation term
            log_prob = action_dist.log_prob(action).sum(-1)
            actor_loss += 0.1 * log_prob  # NOTE: currently hand-coded weight!
            mean_log_prob = log_prob.mean().item()
        else:
            mean_log_prob = 0.0

        actor_loss = actor_loss.mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        for param in self.actor.parameters():
            if param.grad is not None:
                param.grad.data.clamp_(-1, 1)
        self.actor_optimizer.step()

        # update_actor is called at the delayed TD3 policy frequency during
        # BTD Phase 2, so update the target policy only after the online policy
        # has taken its optimizer step.  getattr keeps ordinary Phase-1 FB
        # training and legacy checkpoints unchanged.
        actor_target = getattr(self, "actor_target", None)
        if actor_target is not None:
            self.soft_update_params(
                network=self.actor,
                target_network=actor_target,
                tau=self._tau,
            )

        metrics = {
            "train/actor_loss": actor_loss.item(),
            "train/actor_Q": Q.mean().item(),
            "train/actor_log_prob": mean_log_prob,
        }

        return metrics

    def load(self, filepath: Path):
        """Loads model."""
        pass

    def sample_z(self, size: int) -> torch.Tensor:
        """Samples z in the sphere of radius sqrt(D)."""
        gaussian_random_variable = torch.randn(
            size, self._z_dimension, dtype=torch.float32, device=self._device
        )
        gaussian_random_variable = torch.nn.functional.normalize(
            gaussian_random_variable, dim=1
        )
        z = math.sqrt(self._z_dimension) * gaussian_random_variable

        return z

    @torch.no_grad()
    def sample_goal_z(self, train_goal: torch.Tensor, size: int) -> torch.Tensor:
        """Sample goal-conditioned z's exactly as in main_exorl training."""
        goal_idx = torch.randint(
            0, train_goal.shape[0], (size,), device=train_goal.device
        )
        z = self.FB.backward_representation(train_goal[goal_idx])
        return math.sqrt(self._z_dimension) * torch.nn.functional.normalize(
            z, dim=1
        )

    def infer_z(
        self, observations: torch.Tensor, rewards: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Infers z from observations and rewards. Follows page 17 from:
        https://arxiv.org/pdf/2209.14935.pdf. If no rewards are passed, we
        assume we're inferring z from a goal-reaching task, and thus set z
        directly from the goal state.
        Args:
            observations: tensor of shape [inference_steps, observation_length]
            rewards (optional): tensor of shape [inference_steps, 1]
        Returns:
            z: tensor of shape [z_dimension,]
        """

        with torch.no_grad():
            z = self.FB.backward_representation(observations)

        if rewards is not None:
            z = torch.matmul(rewards.T, z) / rewards.shape[0]  # reward-weighted average

        z = math.sqrt(self._z_dimension) * torch.nn.functional.normalize(z, dim=1)

        z = z.squeeze().cpu().numpy()

        return z

    def predict_q(
        self, observation: torch.Tensor, z: torch.Tensor, action: torch.Tensor
    ):
        """
        Predicts the value of a state-action pair w.r.t. a task. Used as a utility
        function for downstream analysis.
        Args:
            observation: tensor of shape [N, observation_length]
            z: tensor of shape [N, z_dimension]
            action: tensor of shape [N, action_length]
        Returns:
            Qs
        """
        F1, F2 = self.FB.forward_representation(
            observation=observation, z=z, action=action
        )

        # get Qs from F and z
        Q1 = torch.einsum("sd, sd -> s", F1, z)
        Q2 = torch.einsum("sd, sd -> s", F2, z)
        Q = torch.min(Q1, Q2)

        return Q

    @staticmethod
    def soft_update_params(
        network: torch.nn.Sequential, target_network: torch.nn.Sequential, tau: float
    ) -> None:
        """
        Soft updates the target network parameters via Polyak averaging.
        Args:
            network: Online network.
            target_network: Target network.
            tau: Interpolation parameter.
        """

        for param, target_param in zip(
            network.parameters(), target_network.parameters()
        ):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
