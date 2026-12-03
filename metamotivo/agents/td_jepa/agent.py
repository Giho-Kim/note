# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

import json
import pickle
from copy import deepcopy
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import safetensors
import torch
import torch.nn.functional as F

from metamotivo.base import BaseConfig
from metamotivo.envs.utils.gym_spaces import json_to_space, space_to_json

from ...nn_models import _soft_update_params, eval_mode, weight_init
from ..tilt import TiltLatentSelector, weighted_select
from .model import TDJEPAModel, TDJEPAModelConfig


class TDJEPAAgentTrainConfig(BaseConfig):
    lr_predictor: float = 1e-4
    lr_phi: float = 1e-4
    lr_psi: float = 1e-4
    lr_actor: float = 1e-4
    weight_decay: float = 0.0
    encoder_target_tau: float = 0.005
    predictor_target_tau: float = 0.005
    phi_ortho_coef: float = 1.0
    psi_ortho_coef: float = 1.0
    train_goal_ratio: float = 0.5
    predictor_pessimism_penalty: float = 0.0
    actor_pessimism_penalty: float = 0.0
    stddev_clip: float = 0.3
    batch_size: int = 1024
    discount: float = 0.98
    bc_coeff: float = 0.0
    log_eigvals: bool = False
    scale_train_goals: bool = False
    learning_steps: int = 1_000_000
    tilt: bool = False
    tilting_by_z: bool = False
    tilt_beta: float = 0.995
    tilt_temperature: float = 20.0
    tilt_temperature_start: float = 20.0
    tilt_temperature_end: float = 1.0
    tilt_candidate_multiplier: int = 2
    tilt_init_geom_ratio: Optional[float] = None
    tilt_ridge_alpha: float = 1e-3
    tilt_ridge_min: float = 1e-8
    tilt_start_step: int = 0
    tilt_goal: bool = False
    tilt_refresh_interval: int = 1
    tilt_uniform_mix: float = 0.5
    tilt_linear: bool = False
    tilt_free_compete: bool = False


class TDJEPAAgentConfig(BaseConfig):
    name: Literal["TDJEPAAgent"] = "TDJEPAAgent"
    model: TDJEPAModelConfig
    train: TDJEPAAgentTrainConfig
    compile: bool = False

    def build(self, obs_space, action_dim):
        return self.object_class(obs_space, action_dim, self)

    @property
    def object_class(self):
        return TDJEPAAgent


class TDJEPAAgent:
    config_class = TDJEPAAgentConfig

    def __init__(self, obs_space, action_dim, cfg: TDJEPAAgentConfig):
        self.obs_space = obs_space
        self.action_dim = action_dim
        self.cfg = cfg
        self._model: TDJEPAModel = self.cfg.model.build(obs_space, action_dim)
        self.setup_training()
        self.setup_compile()
        self._model.to(self.device)
        self.tilt = None
        if self.cfg.train.tilt:
            initial_z = self._model.sample_z(self.cfg.train.batch_size, device=self.device)
            self.tilt = TiltLatentSelector(
                z=initial_z,
                beta=self.cfg.train.tilt_beta,
                temperature=self.cfg.train.tilt_temperature,
                candidate_multiplier=self.cfg.train.tilt_candidate_multiplier,
                init_geom_ratio=self.cfg.train.tilt_init_geom_ratio,
                uniform_mix=self.cfg.train.tilt_uniform_mix,
                linear=self.cfg.train.tilt_linear,
            )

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
        """(Re)builds self.tilt from scratch -- see FB.enable_tilt. Safe to
        call after __init__ (e.g. BTD Phase 2, where tilt should score
        candidates against the reinitialized/retrained phi rather than
        Phase 1's) -- previous tilt state is discarded.

        self.cfg (and cfg.train) are frozen pydantic models (model_config has
        frozen=True) -- cfg.train.x = ... would raise, so this rebuilds both
        via model_copy(update=...) and rebinds self.cfg (a plain attribute on
        this object, not itself frozen) to the new instance. Every read of
        self.cfg.train.* elsewhere (_tilt_active, _tilt_score_this_step, the
        wrapper's _tilt_temperature, ...) resolves self.cfg at call time, so
        this takes effect immediately."""
        new_train_cfg = self.cfg.train.model_copy(
            update={
                "tilt": True,
                "tilting_by_z": tilting_by_z,
                "tilt_ridge_alpha": tilt_ridge_alpha,
                "tilt_ridge_min": tilt_ridge_min,
                "tilt_start_step": tilt_start_step,
                "tilt_goal": tilt_goal,
                "tilt_refresh_interval": max(1, tilt_refresh_interval),
                "tilt_temperature_start": tilt_temperature_start,
                "tilt_temperature_end": tilt_temperature_end,
                "tilt_free_compete": tilt_free_compete,
            }
        )
        self.cfg = self.cfg.model_copy(update={"train": new_train_cfg})

        initial_z = self._model.sample_z(self.cfg.train.batch_size, device=self.device)
        self.tilt = TiltLatentSelector(
            z=initial_z,
            beta=tilt_beta,
            temperature=tilt_temperature,
            candidate_multiplier=tilt_candidate_multiplier,
            init_geom_ratio=tilt_init_geom_ratio,
            uniform_mix=tilt_uniform_mix,
            linear=tilt_linear,
        )

    @property
    def device(self):
        return self._model.device

    @property
    def optimizer_dict(self):
        optimizers = {
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "phi_encoder_optimizer": self.phi_encoder_optimizer.state_dict(),
            "phi_predictor_optimizer": self.phi_predictor_optimizer.state_dict(),
        }
        if not self.cfg.model.symmetric:
            optimizers["psi_encoder_optimizer"] = self.psi_encoder_optimizer.state_dict()
            optimizers["psi_predictor_optimizer"] = self.psi_predictor_optimizer.state_dict()
        return optimizers

    def setup_training(self) -> None:
        self._model.train(True)
        self._model.requires_grad_(True)
        self._model.apply(weight_init)
        self._model._prepare_for_train()  # ensure that target nets are initialized after applying the weights

        self.phi_encoder_optimizer = torch.optim.Adam(
            list(self._model._phi_mlp_encoder.parameters()) + list(self._model._phi_rgb_encoder.parameters()),
            lr=self.cfg.train.lr_phi,
            capturable=False,
            weight_decay=self.cfg.train.weight_decay,
        )
        self.phi_predictor_optimizer = torch.optim.Adam(
            self._model._phi_predictor.parameters(),
            lr=self.cfg.train.lr_predictor,
            capturable=False,
            weight_decay=self.cfg.train.weight_decay,
        )
        self.actor_optimizer = torch.optim.Adam(
            self._model._actor.parameters(),
            lr=self.cfg.train.lr_actor,
            capturable=False,
            weight_decay=self.cfg.train.weight_decay,
        )

        # parameter lists will be used for target update
        self._phi_predictor_paramlist = tuple(x for x in self._model._phi_predictor.parameters())
        self._target_phi_predictor_paramlist = tuple(x for x in self._model._target_phi_predictor.parameters())
        self._phi_mlp_encoder_paramlist = tuple(x for x in self._model._phi_mlp_encoder.parameters())
        self._target_phi_mlp_encoder_paramlist = tuple(x for x in self._model._target_phi_mlp_encoder.parameters())

        if not self.cfg.model.symmetric:
            self.psi_encoder_optimizer = torch.optim.Adam(
                list(self._model._psi_mlp_encoder.parameters()) + list(self._model._psi_rgb_encoder.parameters()),
                lr=self.cfg.train.lr_psi,
                capturable=False,
                weight_decay=self.cfg.train.weight_decay,
            )
            self.psi_predictor_optimizer = torch.optim.Adam(
                self._model._psi_predictor.parameters(),
                lr=self.cfg.train.lr_predictor,
                capturable=False,
                weight_decay=self.cfg.train.weight_decay,
            )

            # parameter lists will be used for target update
            self._psi_predictor_paramlist = tuple(x for x in self._model._psi_predictor.parameters())
            self._target_psi_predictor_paramlist = tuple(x for x in self._model._target_psi_predictor.parameters())
            self._psi_mlp_encoder_paramlist = tuple(x for x in self._model._psi_mlp_encoder.parameters())
            self._target_psi_mlp_encoder_paramlist = tuple(x for x in self._model._target_psi_mlp_encoder.parameters())

        # precompute some useful variables
        self.off_diag = 1 - torch.eye(self.cfg.train.batch_size, self.cfg.train.batch_size, device=self.device)
        self.off_diag_sum = self.off_diag.sum()

    def setup_compile(self):
        print(f"compile {self.cfg.compile}")
        if self.cfg.compile:
            mode = "reduce-overhead"
            print(f"compiling with mode '{mode}'")
            self.update_tdjepa_asym = torch.compile(self.update_tdjepa_asym, mode=mode)
            self.update_tdjepa_sym = torch.compile(self.update_tdjepa_sym, mode=mode)
            self.update_actor = torch.compile(self.update_actor, mode=mode)
            # feel free to re-enable compilation if https://github.com/pytorch/pytorch/issues/166604 is resolved
            # self.sample_mixed_z = torch.compile(self.sample_mixed_z, mode=mode, fullgraph=True)
            self.augment_image = torch.compile(self.augment_image, mode=mode)
            self.encode_image = torch.compile(self.encode_image, mode=mode)

    def act(self, obs: torch.Tensor, z: torch.Tensor, mean: bool = True) -> torch.Tensor:
        return self._model.act(obs, z, mean)

    def _tilt_active(self, step: Optional[int]) -> bool:
        if self.tilt is None:
            return False
        if step is None:
            return True
        return step >= self.cfg.train.tilt_start_step

    @torch.no_grad()
    def _tilt_free_compete_select(self) -> torch.Tensor:
        """See FB._tilt_free_compete_select: pool the sphere and goal
        candidate pools (same shared Gram/score scale, so directly
        comparable) and jointly weighted_select batch_size z's from the
        union -- whichever pool actually carries more leverage wins more of
        the batch, instead of the fixed train_goal_ratio split used for the
        Gram's own bookkeeping. Requires both caches to be populated
        (checked by the caller)."""
        combined_z = torch.cat([self.tilt._candidate_z, self.tilt.goal_candidate_z], dim=0)
        combined_score = torch.cat(
            [self.tilt._candidate_score, self.tilt.goal_candidate_score], dim=0
        )
        idx, self.tilt.last_prob_min, self.tilt.last_prob_max = weighted_select(
            combined_score, self.tilt.temperature, self.cfg.train.batch_size,
            self.tilt.uniform_mix, self.tilt.linear,
        )
        return combined_z[idx]

    def _tilt_score_this_step(self, step: Optional[int]) -> bool:
        """See FB._tilt_score_this_step: z's are always freshly sampled every
        step; only the informed (leverage-weighted) selection among an
        oversampled candidate pool, and the resulting Gram/feat_ms update, are
        amortized to every tilt_refresh_interval-th step."""
        if not self._tilt_active(step):
            return False
        if step is None:
            return True
        return (step - self.cfg.train.tilt_start_step) % self.cfg.train.tilt_refresh_interval == 0

    @torch.no_grad()
    def sample_mixed_z(
        self,
        train_goal: Optional[torch.Tensor] = None,
        init_features: Optional[torch.Tensor] = None,
        init_timesteps: Optional[torch.Tensor] = None,
        step: Optional[int] = None,
        return_goal_features: bool = False,
        goal_mask: Optional[torch.Tensor] = None,
        score: bool = True,
        *args,
        use_tilt: bool = True,
        **kwargs,
    ):
        # samples a batch from the z distribution used to update the networks
        if goal_mask is None:
            goal_mask = (
                torch.rand(self.cfg.train.batch_size, device=self.device)
                < self.cfg.train.train_goal_ratio
            )
        sphere_mask = ~goal_mask
        sphere_count = int(sphere_mask.sum().item())
        tilt_active = use_tilt and self._tilt_active(step)
        if not tilt_active:
            z = self._model.sample_z(self.cfg.train.batch_size, device=self.device)
        else:
            if sphere_count > 0 and self.tilt.z.shape[0] != sphere_count:
                raise ValueError(
                    "Sphere tilt pool size does not match the non-goal batch size."
                )
            z = torch.empty(
                (self.cfg.train.batch_size, self.tilt.z.shape[-1]),
                device=self.tilt.z.device,
                dtype=self.tilt.z.dtype,
            )
            if sphere_count > 0:
                z[sphere_mask] = self.tilt.z
        goal_features = None
        goal_fraction = float(goal_mask.float().mean())
        if train_goal is not None:
            if goal_mask.any() and tilt_active:
                if init_features is None or init_timesteps is None:
                    raise ValueError(
                        "Goal Gram update requires initial-state features and timesteps."
                    )
                z = z.clone()
                selected_z, goal_features = self.sample_goal_z_candidates(
                    train_goal=train_goal,
                    init_features=init_features,
                    init_timesteps=init_timesteps,
                    size=int(goal_mask.sum().item()),
                    tilt_selection=self.cfg.train.tilt_goal,
                    return_features=True,
                    score=score,
                )
                z[goal_mask] = selected_z
            else:
                # torch.where returns a new tensor, so tilt.z is never mutated.
                perm = torch.randperm(self.cfg.train.batch_size, device=self.device)
                goals = self.project_train_goals(train_goal[perm])
                z = torch.where(goal_mask.unsqueeze(-1), goals, z)
        if return_goal_features:
            return z, goal_features, goal_fraction
        return z

    @torch.no_grad()
    def sample_goal_z_candidates(
        self,
        train_goal: torch.Tensor,
        init_features: torch.Tensor,
        init_timesteps: torch.Tensor,
        size: int,
        tilt_selection: bool,
        return_features: bool = False,
        score: bool = True,
    ):
        """Build a goal candidate pool and optionally select from it by tilt score.

        score=False skips the expensive oversampled-candidate leverage scoring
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
                z = self.project_train_goals(train_goal[goal_idx])
            return (z, None) if return_features else z

        candidate_size = self.cfg.train.tilt_candidate_multiplier * size
        goal_idx = torch.randint(
            0, train_goal.shape[0], (candidate_size,), device=train_goal.device
        )
        z_candidates = self.project_train_goals(train_goal[goal_idx])

        # Same states_per_candidate averaging as TiltLatentSelector.refresh: score
        # each candidate goal z against several independently sampled states and
        # average the FEATURE (not the raw scores -- see refresh's docstring for
        # why averaging scores directly would be Jensen-inequality-biased), then
        # rescore the averaged feature for the actual selection.
        k = max(1, self.tilt.states_per_candidate)
        z_repeated = z_candidates.repeat_interleave(k, dim=0)
        score_features = self.tilt.sample_init_features(
            init_features=init_features,
            init_timesteps=init_timesteps,
            num_samples=candidate_size * k,
        )
        score_repeated, feat_repeated = self._tilt_score_rows(
            rows=score_features,
            z=z_repeated,
        )
        goal_features = feat_repeated.view(candidate_size, k, -1).mean(dim=1)
        if k == 1:
            candidate_score = score_repeated
        elif getattr(self.tilt, "score_mode", "leverage") == "td":
            candidate_score = score_repeated.view(candidate_size, k).mean(dim=1)
        else:
            candidate_score = self.score_from_features(goal_features, z_candidates)
        if tilt_selection:
            selected_idx, self.tilt.last_prob_min, self.tilt.last_prob_max = (
                weighted_select(
                    candidate_score, self.tilt.temperature, size, self.tilt.uniform_mix,
                    self.tilt.linear,
                )
            )
            self.tilt.goal_candidate_z = z_candidates
            self.tilt.goal_candidate_score = candidate_score
        else:
            selected_idx = torch.randperm(candidate_size, device=train_goal.device)[
                :size
            ]
        selected_z = z_candidates[selected_idx]
        if return_features:
            return selected_z, goal_features
        return selected_z

    @torch.no_grad()
    def project_train_goals(self, train_goal: torch.Tensor) -> torch.Tensor:
        # NOTE: this assumes that train_goal has already been passed through the
        # psi_rgb_encoder and obs_normalizer. In symmetric mode psi and phi share it.
        goals = (
            self._model._phi_mlp_encoder(train_goal)
            if self.cfg.model.symmetric
            else self._model._psi_mlp_encoder(train_goal)
        )
        if self.cfg.train.scale_train_goals:
            inv_cov = torch.inverse(
                self._model._z_cov
                + 1e-6 * torch.eye(*self._model._z_cov.size(), device=goals.device)
            )
            goals = torch.matmul(goals, inv_cov)
        return self._model.project_z(goals)

    @torch.no_grad()
    def augment_image(self, obs, next_obs):
        """
        Augments observations when training from pixels, does nothing otherwise.
        """
        return self._model._augmentator(obs), self._model._augmentator(next_obs)

    def encode_image(self, obs, next_obs):
        """
        Encodes observations when training from pixels, does nothing otherwise.
        """
        with torch.no_grad():
            phi_next_obs = self._model._phi_rgb_encoder(next_obs)
            psi_next_obs = phi_next_obs if self.cfg.model.symmetric else self._model._psi_rgb_encoder(next_obs)
        phi_obs = self._model._phi_rgb_encoder(obs)
        psi_obs = phi_obs if self.cfg.model.symmetric else self._model._psi_rgb_encoder(obs)
        return phi_obs, phi_next_obs, psi_obs, psi_next_obs

    def update(self, replay_buffer, step: int, init_obs=None, init_steps=None) -> Dict[str, torch.Tensor]:
        batch = replay_buffer["train"].sample(self.cfg.train.batch_size)

        obs, action, next_obs, terminated = (
            batch["observation"].to(self.device),
            batch["action"].to(self.device),
            batch["next"]["observation"].to(self.device),
            batch["next"]["terminated"].to(self.device),
        )
        discount = self.cfg.train.discount * ~terminated

        self._model._obs_normalizer(obs)
        self._model._obs_normalizer(next_obs)
        with torch.no_grad(), eval_mode(self._model._obs_normalizer):
            obs, next_obs = self._model._obs_normalizer(obs), self._model._obs_normalizer(next_obs)

        if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()

        obs, next_obs = self.augment_image(obs, next_obs)
        phi_obs, phi_next_obs, psi_obs, psi_next_obs = self.encode_image(obs, next_obs)

        phi_init_obs = None
        tilt_init_steps = None
        sphere_features = None
        goal_mask = (
            torch.rand(self.cfg.train.batch_size, device=self.device)
            < self.cfg.train.train_goal_ratio
        )
        sphere_count = int((~goal_mask).sum().item())
        score_this_step = self._tilt_score_this_step(step)
        td_mode = self.tilt is not None and getattr(self.tilt, "score_mode", "leverage") == "td"
        if td_mode:
            # TD mode scores candidates on this batch's transitions; the rows
            # handed to the selector are transition indices, sampled uniformly.
            self._tilt_td_batch = (phi_obs, action, phi_next_obs, psi_next_obs, discount)
            td_rows = torch.arange(self.cfg.train.batch_size, device=self.device)
            td_steps = torch.zeros_like(td_rows)
        if self._tilt_active(step) and sphere_count > 0:
            if init_obs is None:
                raise ValueError("TD-JEPA tilt requires init_obs during training.")
            if init_steps is None:
                raise ValueError("TD-JEPA tilt requires init_steps during training.")
            with torch.no_grad(), eval_mode(self._model._obs_normalizer):
                init_obs = torch.as_tensor(init_obs, dtype=torch.float32, device=self.device)
                tilt_init_steps = torch.as_tensor(init_steps, dtype=torch.long, device=self.device)
                init_obs = self._model._obs_normalizer(init_obs)
                init_obs = self._model._augmentator(init_obs)
                phi_init_obs = self._model._phi_rgb_encoder(init_obs)
                if td_mode:
                    phi_init_obs, tilt_init_steps = td_rows, td_steps
                if score_this_step:
                    _, sphere_features = self.tilt.refresh(
                        init_features=phi_init_obs,
                        init_timesteps=tilt_init_steps,
                        sample_z=lambda size: self._model.sample_z(size, device=self.device),
                        score_fn=lambda rows, z_candidates: self._tilt_score_rows(
                            rows=rows,
                            z=z_candidates,
                        ),
                        score_from_features_fn=self.score_from_features,
                        update_gram=False,
                        return_features=True,
                        num_samples=sphere_count,
                    )
                else:
                    # Cheap path: no new forward passes -- re-select from the
                    # last refresh()'s cached candidate pool at the current
                    # temperature (see TiltLatentSelector.resample).
                    self.tilt.resample(n=sphere_count)
        elif self._tilt_active(step):
            if init_obs is None:
                raise ValueError("TD-JEPA tilt requires init_obs during training.")
            if init_steps is None:
                raise ValueError("TD-JEPA tilt requires init_steps during training.")
            with torch.no_grad(), eval_mode(self._model._obs_normalizer):
                init_obs = torch.as_tensor(
                    init_obs, dtype=torch.float32, device=self.device
                )
                tilt_init_steps = torch.as_tensor(
                    init_steps, dtype=torch.long, device=self.device
                )
                init_obs = self._model._obs_normalizer(init_obs)
                init_obs = self._model._augmentator(init_obs)
                phi_init_obs = self._model._phi_rgb_encoder(init_obs)
            if td_mode:
                phi_init_obs, tilt_init_steps = td_rows, td_steps

        z, goal_features, goal_fraction = self.sample_mixed_z(
            train_goal=psi_next_obs,
            init_features=phi_init_obs,
            init_timesteps=tilt_init_steps,
            step=step,
            return_goal_features=True,
            goal_mask=goal_mask,
            score=score_this_step,
        )
        if (
            self.tilt is not None
            and self.cfg.train.tilt_free_compete
            and self._tilt_active(step)
            and self.tilt._candidate_z is not None
            and self.tilt.goal_candidate_z is not None
        ):
            z = self._tilt_free_compete_select()
        if sphere_features is not None:
            gram_batches = [(sphere_features, 1.0 - goal_fraction)]
            if goal_features is not None:
                gram_batches.append((goal_features, goal_fraction))
            self.tilt.update_gram(gram_batches)
        z = z.clone()
        critic_z = z
        if getattr(self, "_tilt_actor_only", False) and self._tilt_active(step):
            critic_z = self.sample_mixed_z(train_goal=psi_next_obs, use_tilt=False)

        metrics = self.update_tdjepa(
            phi_obs=phi_obs,
            psi_obs=psi_obs,
            action=action,
            discount=discount,
            phi_next_obs=phi_next_obs,
            psi_next_obs=psi_next_obs,
            z=critic_z,
        )

        if self.cfg.train.log_eigvals:
            with torch.no_grad():
                # eigvalsh cannot be compiled, so we compute it here
                eigvals = torch.linalg.eigvalsh(self._model._z_cov).sort()[0].flip(0)
                area_under_eigval_cumsum = eigvals.cumsum(0).mean() / eigvals.sum()
                area_under_unif_cumsum = torch.ones_like(eigvals).cumsum(0).mean() / len(eigvals)
                metrics.update(
                    {
                        "eigval_ratio": eigvals[-1] / eigvals[0],
                        "eigenval_early_enrichment": area_under_eigval_cumsum - area_under_unif_cumsum,
                    }
                )

        metrics.update(
            self.update_actor(
                phi_obs=phi_obs.detach(),
                action=action,
                z=z,
            )
        )

        with torch.no_grad():
            _soft_update_params(self._phi_predictor_paramlist, self._target_phi_predictor_paramlist, self.cfg.train.predictor_target_tau)
            _soft_update_params(self._phi_mlp_encoder_paramlist, self._target_phi_mlp_encoder_paramlist, self.cfg.train.encoder_target_tau)
            if not self.cfg.model.symmetric:
                _soft_update_params(
                    self._psi_predictor_paramlist, self._target_psi_predictor_paramlist, self.cfg.train.predictor_target_tau
                )
                _soft_update_params(
                    self._psi_mlp_encoder_paramlist, self._target_psi_mlp_encoder_paramlist, self.cfg.train.encoder_target_tau
                )

        return metrics

    def score_from_features(self, v_metric, z):
        """Leverage score of an already-computed (possibly multi-state-averaged)
        feature -- split out of score_and_grad so callers that already have a
        feature (e.g. tilt.refresh scoring an average over several states per
        candidate) don't have to rerun the encoder/predictor to rescore it."""
        if getattr(self.tilt, "score_mode", "leverage") == "norm":
            query = self.tilt.normalized_features(v_metric)
            return query.square().sum(dim=1) / self.tilt.n_eff
        with torch.no_grad():
            trace_G = torch.trace(self.tilt.gram)
            lam = torch.maximum(
                self.cfg.train.tilt_ridge_alpha * trace_G / self.tilt.gram.shape[0],
                torch.tensor(
                    self.cfg.train.tilt_ridge_min,
                    device=self.tilt.gram.device,
                    dtype=self.tilt.gram.dtype,
                ),
            )
            identity = torch.eye(v_metric.shape[-1], device=v_metric.device, dtype=v_metric.dtype)
            ginv = torch.linalg.pinv(self.tilt.gram + lam * identity)

        # The Gram is built from tilt.normalized_features(v_metric), so the
        # query must go through the same transform to keep the leverage score
        # consistent.
        query = z if self.cfg.train.tilting_by_z else self.tilt.normalized_features(v_metric)
        qg = query @ ginv
        # /n_eff puts the quadratic form back on the classical finite-sample
        # leverage scale (see TiltLatentSelector.n_eff) so temperature is
        # interpretable against an O(1) score instead of a beta-dependent one.
        return torch.sum(qg * query, dim=1) / self.tilt.n_eff

    def _tilt_score_rows(self, rows, z):
        """Tilt scorer for the selector: phi features for leverage/norm,
        transition indices into self._tilt_td_batch for td."""
        if getattr(self.tilt, "score_mode", "leverage") == "td":
            return self.td_score_and_features(rows, z)
        return self.score_and_grad(phi_obs=rows, z=z)

    @torch.no_grad()
    def td_score_and_features(self, rows, z):
        """Squared TD error of the task value Q_z(s,a) = Pred_phi(phi(s),a,z)^T z on
        dataset transitions -- the TD-JEPA predictor residual (the per-sample
        training loss) projected on z, i.e. the error of the value the actor
        optimises:

            target  = psi_bar(s') + gamma_t * pess(Pred_phi_bar(phi_bar(s'), pi(s',z), z))
            delta_i = (Pred_phi_i(phi(s),a,z) - target)^T z,  score = mean_i delta_i^2

        Networks, pessimism and the psi/phi reward embedding follow
        update_tdjepa_{asym,sym}; a' is the actor's mean action (deterministic
        scoring, like score_and_grad). The returned feature is the averaged
        target predictor at (s', pi(s',z)), the same feature type as leverage
        scoring, so the Gram/diagnostics stay comparable at no extra pass."""
        phi_obs, action, phi_next_obs, psi_next_obs, discount = (
            tensor[rows] for tensor in self._tilt_td_batch
        )
        next_phi_enc = self._model._target_phi_mlp_encoder(phi_next_obs)
        actor_in = next_phi_enc if self.cfg.model.actor_use_full_encoder else phi_next_obs
        next_action = self.sample_action_from_latent(actor_in, z, mean=True)
        target_preds = self._model._target_phi_predictor(next_phi_enc, z, next_action)
        if target_preds.ndim == 2:
            target_preds = target_preds.unsqueeze(0)
        target_pred = (target_preds[0] if target_preds.shape[0] == 1 else
                       self.get_targets_uncertainty(
                           target_preds, self.cfg.train.predictor_pessimism_penalty)[2])
        reward_enc = (next_phi_enc if self.cfg.model.symmetric
                      else self._model._target_psi_mlp_encoder(psi_next_obs))
        target = ((reward_enc + discount * target_pred) * z).sum(-1)
        preds = self._model._phi_predictor(self._model._phi_mlp_encoder(phi_obs), z, action)
        if preds.ndim == 2:
            preds = preds.unsqueeze(0)
        score = ((preds * z).sum(-1) - target).square().mean(dim=0)
        return score, target_preds.mean(dim=0)

    def score_and_grad(self, phi_obs, z):
        z = z.detach().clone().requires_grad_(True)

        with torch.no_grad():
            phi_enc = self._model._target_phi_mlp_encoder(phi_obs)
            actor_in = phi_enc if self.cfg.model.actor_use_full_encoder else phi_obs
            # Keep leverage scoring deterministic by evaluating the actor's mean
            # action.  Other training paths continue to sample from the policy.
            action = self.sample_action_from_latent(actor_in, z, mean=True)

        target_phi_predictors = self._model._target_phi_predictor(phi_enc, z, action)
        if target_phi_predictors.ndim == 3:
            v = target_phi_predictors.mean(dim=0)
        else:
            v = target_phi_predictors

        v_metric = v
        score = self.score_from_features(v_metric, z)
        return score, v_metric

    def sample_action_from_latent(self, latent: torch.Tensor, z: torch.Tensor, mean: bool = False) -> torch.Tensor:
        dist = self._model._actor(latent, z, self._model.cfg.actor_std)
        if mean:
            return dist.mean
        action = dist.sample(clip=self.cfg.train.stddev_clip)
        return action

    def _orth_loss(self, enc: torch.Tensor):
        Cov = torch.matmul(enc, enc.T)
        diag = -Cov.diag().mean()
        offdiag = 0.5 * (Cov * self.off_diag).pow(2).sum() / self.off_diag_sum
        loss = offdiag + diag
        return loss, diag, offdiag

    def update_tdjepa(
        self,
        phi_obs: torch.Tensor,
        psi_obs: torch.Tensor,
        action: torch.Tensor,
        discount: torch.Tensor,
        phi_next_obs: torch.Tensor,
        psi_next_obs: torch.Tensor,
        z: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if self.cfg.model.symmetric:
            return self.update_tdjepa_sym(phi_obs=phi_obs, action=action, discount=discount, phi_next_obs=phi_next_obs, z=z)
        return self.update_tdjepa_asym(
            phi_obs=phi_obs, psi_obs=psi_obs, action=action, discount=discount, phi_next_obs=phi_next_obs, psi_next_obs=psi_next_obs, z=z
        )

    def update_tdjepa_asym(
        self,
        phi_obs: torch.Tensor,
        psi_obs: torch.Tensor,
        action: torch.Tensor,
        discount: torch.Tensor,
        phi_next_obs: torch.Tensor,
        psi_next_obs: torch.Tensor,
        z: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            # encode next obs
            next_phi_enc = self._model._target_phi_mlp_encoder(phi_next_obs)  # batch x phi_dim
            next_psi_enc = self._model._target_psi_mlp_encoder(psi_next_obs)  # batch x psi_dim
            # compute next action
            actor_in = next_phi_enc if self.cfg.model.actor_use_full_encoder else phi_next_obs
            next_action = self.sample_action_from_latent(actor_in, z)
            # compute target predictor Pred_phi(phi(s'), a', z)
            target_phi_predictors = self._model._target_phi_predictor(next_phi_enc, z, next_action)  # num_parallel x batch x psi_dim
            _, _, target_phi_predictor = self.get_targets_uncertainty(
                target_phi_predictors, self.cfg.train.predictor_pessimism_penalty
            )  # batch x psi_dim
            td_target_phi = next_psi_enc + discount * target_phi_predictor  # batch x psi_dim
            # compute target predictor Pred_psi(psi(s'), a', z)
            target_psi_predictors = self._model._target_psi_predictor(next_psi_enc, z, next_action)  # num_parallel x batch x phi_dim
            _, _, target_psi_predictor = self.get_targets_uncertainty(
                target_psi_predictors, self.cfg.train.predictor_pessimism_penalty
            )  # batch x phi_dim
            td_target_psi = next_phi_enc + discount * target_psi_predictor  # batch x phi_dim

        # compute predictor Pred_phi(phi(s), a, z)
        phi_enc = self._model._phi_mlp_encoder(phi_obs)  # batch x phi_dim
        phi_preds = self._model._phi_predictor(phi_enc, z, action)  # num_parallel x batch x psi_dim
        # compute predictor Pred_psi(psi(s), a, z)
        psi_enc = self._model._psi_mlp_encoder(psi_obs)  # batch x psi_dim
        psi_preds = self._model._psi_predictor(psi_enc, z, action)  # num_parallel x batch x phi_dim

        # compute td-jepa losses
        phi_tdjepa_loss = (phi_preds - td_target_phi).pow(2).sum(-1).mean()
        psi_tdjepa_loss = (psi_preds - td_target_psi).pow(2).sum(-1).mean()
        tdjepa_loss = phi_tdjepa_loss + psi_tdjepa_loss

        # compute orthonormality losses
        phi_orth_loss, phi_orth_loss_diag, phi_orth_loss_offdiag = self._orth_loss(phi_enc)
        psi_orth_loss, psi_orth_loss_diag, psi_orth_loss_offdiag = self._orth_loss(psi_enc)

        total_loss = tdjepa_loss + self.cfg.train.phi_ortho_coef * phi_orth_loss + self.cfg.train.psi_ortho_coef * psi_orth_loss

        self.phi_predictor_optimizer.zero_grad(set_to_none=True)
        self.psi_predictor_optimizer.zero_grad(set_to_none=True)
        self.phi_encoder_optimizer.zero_grad(set_to_none=True)
        self.psi_encoder_optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        self.phi_predictor_optimizer.step()
        self.psi_predictor_optimizer.step()
        self.phi_encoder_optimizer.step()
        self.psi_encoder_optimizer.step()

        self._model._update_z_stats(psi_enc)

        with torch.no_grad():
            output_metrics = {
                "phi_encoder": phi_enc.mean(),
                "psi_encoder": psi_enc.mean(),
                "phi_encoder_norm": torch.norm(phi_enc, dim=-1).mean(),
                "psi_encoder_norm": torch.norm(psi_enc, dim=-1).mean(),
                "z_norm": torch.norm(z, dim=-1).mean(),
                "tdjepa_loss": tdjepa_loss,
                "phi_orth_loss": phi_orth_loss,
                "phi_orth_loss_diag": phi_orth_loss_diag,
                "phi_orth_loss_offdiag": phi_orth_loss_offdiag,
                "psi_orth_loss": psi_orth_loss,
                "psi_orth_loss_diag": psi_orth_loss_diag,
                "psi_orth_loss_offdiag": psi_orth_loss_offdiag,
                "total_loss": total_loss,
                "td_target_phi": td_target_phi.mean(),
                "phi_tdjepa_loss": phi_tdjepa_loss,
                "psi_tdjepa_loss": psi_tdjepa_loss,
            }
        return output_metrics

    def update_tdjepa_sym(
        self,
        phi_obs: torch.Tensor,
        action: torch.Tensor,
        discount: torch.Tensor,
        phi_next_obs: torch.Tensor,
        z: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            # encode next obs
            next_phi_enc = self._model._target_phi_mlp_encoder(phi_next_obs)  # batch x phi_dim
            # compute next action
            actor_in = next_phi_enc if self.cfg.model.actor_use_full_encoder else phi_next_obs
            next_action = self.sample_action_from_latent(actor_in, z)
            # compute target predictor Pred_phi(phi(s'), a', z)
            target_phi_predictors = self._model._target_phi_predictor(next_phi_enc, z, next_action)  # num_parallel x batch x phi_dim
            _, _, target_phi_predictor = self.get_targets_uncertainty(
                target_phi_predictors, self.cfg.train.predictor_pessimism_penalty
            )  # batch x psi_dim
            td_target_phi = next_phi_enc + discount * target_phi_predictor  # batch x phi_dim

        # compute predictor Pred_phi(phi(s), a, z)
        phi_enc = self._model._phi_mlp_encoder(phi_obs)  # batch x phi_dim
        phi_preds = self._model._phi_predictor(phi_enc, z, action)  # num_parallel x batch x phi_dim

        # compute td-jepa losses
        phi_tdjepa_loss = (phi_preds - td_target_phi).pow(2).sum(-1).mean()
        tdjepa_loss = phi_tdjepa_loss

        # compute orthonormality losses
        phi_orth_loss, phi_orth_loss_diag, phi_orth_loss_offdiag = self._orth_loss(phi_enc)

        total_loss = tdjepa_loss + self.cfg.train.phi_ortho_coef * phi_orth_loss

        self.phi_predictor_optimizer.zero_grad(set_to_none=True)
        self.phi_encoder_optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        self.phi_predictor_optimizer.step()
        self.phi_encoder_optimizer.step()

        self._model._update_z_stats(phi_enc)

        with torch.no_grad():
            output_metrics = {
                "phi_encoder": phi_enc.mean(),
                "phi_encoder_norm": torch.norm(phi_enc, dim=-1).mean(),
                "z_norm": torch.norm(z, dim=-1).mean(),
                "tdjepa_loss": tdjepa_loss,
                "phi_orth_loss": phi_orth_loss,
                "phi_orth_loss_diag": phi_orth_loss_diag,
                "phi_orth_loss_offdiag": phi_orth_loss_offdiag,
                "total_loss": total_loss,
                "td_target_phi": td_target_phi.mean(),
                "phi_tdjepa_loss": phi_tdjepa_loss,
            }
        return output_metrics

    def reinit_for_btd_phase2(
        self,
        lr_phi: float,
        lr_predictor: float,
        lr_actor: float,
        reinitialize_forward: bool = True,
        reinitialize_actor: bool = True,
    ) -> None:
        """Prepare phi (F's role) and the actor for BTD Phase 2.

        Phase-1 weights can be independently reinitialized or kept. Fresh
        optimizers are always installed. psi (B's role) remains untouched and
        is frozen by the caller. The asymmetric psi predictor is grouped with
        the forward-role reset because Phase 2 does not preserve its Phase-1
        bidirectional prediction objective.
        """
        reinit_modules = []
        if reinitialize_forward:
            reinit_modules.extend(
                (
                    self._model._phi_rgb_encoder,
                    self._model._phi_mlp_encoder,
                    self._model._phi_predictor,
                )
            )
            if not self.cfg.model.symmetric:
                reinit_modules.append(self._model._psi_predictor)
        if reinitialize_actor:
            reinit_modules.append(self._model._actor)
        for module in reinit_modules:
            for submodule in module.modules():
                if hasattr(submodule, "reset_parameters"):
                    submodule.reset_parameters()

        if reinitialize_forward:
            self._model._target_phi_mlp_encoder.load_state_dict(
                self._model._phi_mlp_encoder.state_dict()
            )
            self._model._target_phi_predictor.load_state_dict(
                self._model._phi_predictor.state_dict()
            )
            if not self.cfg.model.symmetric:
                self._model._target_psi_predictor.load_state_dict(
                    self._model._psi_predictor.state_dict()
                )

        self.phi_encoder_optimizer = torch.optim.Adam(
            list(self._model._phi_mlp_encoder.parameters()) + list(self._model._phi_rgb_encoder.parameters()),
            lr=lr_phi,
            capturable=False,
            weight_decay=self.cfg.train.weight_decay,
        )
        self.phi_predictor_optimizer = torch.optim.Adam(
            self._model._phi_predictor.parameters(),
            lr=lr_predictor,
            capturable=False,
            weight_decay=self.cfg.train.weight_decay,
        )
        self.actor_optimizer = torch.optim.Adam(
            self._model._actor.parameters(),
            lr=lr_actor,
            capturable=False,
            weight_decay=self.cfg.train.weight_decay,
        )
        # BTD Phase 2 follows the same high-level target-policy scheme as FB:
        # bootstrap through a frozen target actor and update it only after a
        # delayed online-actor step. The regular TD-JEPA training path remains
        # unchanged and does not use this module.
        self._btd_actor_target = deepcopy(self._model._actor)
        self._btd_actor_target.requires_grad_(False)
        if not self.cfg.model.symmetric:
            self.psi_predictor_optimizer = torch.optim.Adam(
                self._model._psi_predictor.parameters(),
                lr=lr_predictor,
                capturable=False,
                weight_decay=self.cfg.train.weight_decay,
            )
        # reset_parameters()/load_state_dict() mutate existing Parameter
        # tensors in place (not new objects), so the *_paramlist tuples
        # setup_training() cached for soft_update_params still point at the
        # right (now-reinitialized) params -- no need to rebuild them.

    def update_critic_btd(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        next_observations: torch.Tensor,
        discounts: torch.Tensor,
        zs: torch.Tensor,
        whitening_matrix: Optional[torch.Tensor],
        step: int,
        update_target: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """BTD Phase 2 critic update: an SF-style Bellman residual on the phi
        side alone (encoder + predictor), bootstrapped off the fixed
        phi_btd(s) reward instead of TD-JEPA's own joint phi/psi consistency
        loss (update_tdjepa*). psi stays frozen throughout -- used here only
        (via psi(observations)) to compute phi_btd(s_t): TD-JEPA uses raw
        psi(s) directly (no whitening matrix, no per-state normalization --
        only the discounted subtrajectory sum used to build the BTD GMM gets
        L2-normalized, see agents/td_jepa/btd.py), so whitening_matrix is
        always None here and kept only so this mirrors FB.update_critic_btd's
        signature exactly (OfflineRLWorkspace.train_btd calls it
        polymorphically)."""
        with torch.no_grad():
            psi_st = self._model.psi(observations)
            phi_btd_st = psi_st @ whitening_matrix.T if whitening_matrix is not None else psi_st
            phi_btd_dot_z = torch.sum(phi_btd_st * zs, dim=1)

            next_phi_obs = self._model._phi_rgb_encoder(self._model._normalize(next_observations))
            target_phi_enc = self._model._target_phi_mlp_encoder(next_phi_obs)
            actor_in = target_phi_enc if self.cfg.model.actor_use_full_encoder else next_phi_obs
            target_actor = getattr(self, "_btd_actor_target", self._model._actor)
            target_dist = target_actor(actor_in, zs, self._model.cfg.actor_std)
            next_action = target_dist.sample(clip=self.cfg.train.stddev_clip)
            target_preds = self._model._target_phi_predictor(target_phi_enc, zs, next_action)
            if target_preds.ndim == 3:
                target_preds = target_preds.mean(dim=0)
            target_Q = torch.sum(target_preds * zs, dim=-1)
            target = phi_btd_dot_z + discounts.squeeze(-1) * target_Q

        phi_obs = self._model._phi_rgb_encoder(self._model._normalize(observations))
        phi_enc = self._model._phi_mlp_encoder(phi_obs)
        preds = self._model._phi_predictor(phi_enc, zs, actions)
        if preds.ndim == 3:
            preds = preds.mean(dim=0)
        Q = torch.sum(preds * zs, dim=-1)
        critic_loss = 0.5 * (Q - target).pow(2).mean()

        self.phi_encoder_optimizer.zero_grad(set_to_none=True)
        self.phi_predictor_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.phi_encoder_optimizer.step()
        self.phi_predictor_optimizer.step()

        if update_target:
            with torch.no_grad():
                _soft_update_params(
                    self._phi_predictor_paramlist, self._target_phi_predictor_paramlist, self.cfg.train.predictor_target_tau
                )
                _soft_update_params(
                    self._phi_mlp_encoder_paramlist, self._target_phi_mlp_encoder_paramlist, self.cfg.train.encoder_target_tau
                )

        return {
            "train/btd_critic_loss": critic_loss.detach(),
            "train/btd_phi_dot_z": phi_btd_dot_z.mean().detach(),
            "train/btd_target_Q": target_Q.mean().detach(),
            "train/btd_Q": Q.mean().detach(),
        }

    def update_btd_actor_target(self) -> None:
        """Soft-update the target actor used only by BTD Phase 2."""
        with torch.no_grad():
            _soft_update_params(
                tuple(self._model._actor.parameters()),
                tuple(self._btd_actor_target.parameters()),
                self.cfg.train.predictor_target_tau,
            )

    def update_actor(
        self,
        phi_obs: torch.Tensor,
        action: torch.Tensor,
        z: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            phi_enc = self._model._phi_mlp_encoder(phi_obs)
        actor_in = phi_enc if self.cfg.model.actor_use_full_encoder else phi_obs
        dist = self._model._actor(actor_in, z, self._model.cfg.actor_std)
        actor_action = dist.sample(clip=self.cfg.train.stddev_clip)
        preds = self._model._phi_predictor(phi_enc, z, actor_action)  # num_parallel x batch x psi_dim
        Qs = (preds * z).sum(-1)  # num_parallel x batch
        _, _, Q = self.get_targets_uncertainty(Qs, self.cfg.train.actor_pessimism_penalty)  # batch
        actor_loss = -Q.mean()

        # compute bc loss
        bc_error = torch.tensor([0.0], device=z.device)
        if self.cfg.train.bc_coeff > 0:
            bc_error = F.mse_loss(actor_action, action)
            bc_loss = self.cfg.train.bc_coeff * bc_error
            actor_loss = (actor_loss / Qs.abs().mean().detach()) + bc_loss

        # optimize actor
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        return {"actor_loss": actor_loss.detach(), "bc_error": bc_error.detach(), "q": Q.mean().detach()}

    def get_targets_uncertainty(
        self, preds: torch.Tensor, pessimism_penalty
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dim = 0
        preds_mean = preds.mean(dim=dim)
        preds_uns = preds.unsqueeze(dim=dim)  # 1 x n_parallel x ...
        preds_uns2 = preds.unsqueeze(dim=dim + 1)  # n_parallel x 1 x ...
        preds_diffs = torch.abs(preds_uns - preds_uns2)  # n_parallel x n_parallel x ...
        num_parallel_scaling = preds.shape[dim] ** 2 - preds.shape[dim]
        preds_unc = (
            preds_diffs.sum(
                dim=(dim, dim + 1),
            )
            / num_parallel_scaling
        )
        return preds_mean, preds_unc, preds_mean - pessimism_penalty * preds_unc

    @classmethod
    def load(cls, path: str, device: Optional[str] = None):
        path = Path(path)
        with (path / "config.json").open() as f:
            loaded_config = json.load(f)
        if device is not None:
            loaded_config["model"]["device"] = device
        config = cls.config_class(**loaded_config)

        if (path / "init_kwargs.pkl").exists():
            # Load arguments from a pickle file
            with (path / "init_kwargs.pkl").open("rb") as f:
                args = pickle.load(f)
            obs_space = args["obs_space"]
            action_dim = args["action_dim"]
        else:
            # load argeuments from a json file
            with (path / "init_kwargs.json").open("r") as f:
                args = json.load(f)
            obs_space = json_to_space(args["obs_space"])
            action_dim = args["action_dim"]

        agent = config.build(obs_space, action_dim)
        optimizers = torch.load(
            str(path / "optimizers.pth"),
            weights_only=True,
            map_location=device,
        )
        for k, v in optimizers.items():
            getattr(agent, k).load_state_dict(v)
        safetensors.torch.load_model(agent._model, path / "model/model.safetensors", device=device)
        agent._model.train()
        agent._model.requires_grad_(True)
        return agent

    def save(self, output_folder: str) -> None:
        output_folder = Path(output_folder)
        output_folder.mkdir(exist_ok=True, parents=True)
        json_dump = self.cfg.model_dump()
        with (output_folder / "config.json").open("w+") as f:
            json.dump(json_dump, f, indent=4)
        # save optimizer
        torch.save(
            self.optimizer_dict,
            output_folder / "optimizers.pth",
        )
        # save model
        model_folder = output_folder / "model"
        model_folder.mkdir(exist_ok=True)
        self._model.save(output_folder=str(model_folder))

        # Save the arguments required to create this agent (in addition to the config)
        init_kwargs = {
            "obs_space": space_to_json(self.obs_space),
            "action_dim": self.action_dim,
        }
        with (output_folder / "init_kwargs.json").open("w") as f:
            json.dump(init_kwargs, f, indent=4)
# CUDA_VISIBLE_DEVICES=1 python main_exorl.py td_jepa walker rnd --tilt --tilt_temperature_start 20 --tilt_temperature_end 20 --eval_tasks stand walk run flip --tilt_ridge_alpha=1e-2 --tilt_init_geom_ratio 0.98 --seed 42 --tilt_candidate_multiplier 2
#  CUDA_VISIBLE_DEVICES=0 python main_exorl.py td_jepa walker rnd --eval_tasks stand walk run flip --seed 46 --dataset_transitions 10000000
# CUDA_VISIBLE_DEVICES=7 python main_exorl.py td_jepa walker rnd --tilt --tilt_temperature_start 20 --tilt_temperature_end 20 --eval_tasks stand walk run flip --tilt_ridge_alpha=1e-2 --tilt_init_geom_ratio 0.98 --seed 46 --tilt_candidate_multiplier 2
# CUDA_VISIBLE_DEVICES=0  python main_exorl.py td_jepa walker rnd --tilt --tilt_temperature_start 20 --tilt_temperature_end 20 --eval_tasks stand walk run flip --tilt_ridge_alpha=1e-2 --tilt_init_geom_ratio 0.98 --seed 44 --tilt_candidate_multiplier 2 --dataset_transitions 100000000
# CUDA_VISIBLE_DEVICES=1 python main_exorl.py fb point_mass_maze rnd --tilt --tilt_temperature_start 10 --tilt_temperature_end 10 --eval_tasks reach_top_left reach_top_right reach_bottom_left reach_bottom_right  --tilt_init_geom_ratio 0.9 --z_mix_ratio 0.5 --seed 43 --tilt_candidate_multiplier 2

# CUDA_VISIBLE_DEVICES=7 python main_exorl.py td_jepa point_mass_maze rnd --eval_tasks reach_top_left reach_top_right reach_bottom_left reach_bottom_right  --seed 43
# --tilt_temperature_start 20 --tilt_temperature_end 20  --tilt_ridge_alpha=1e-1 --tilt_init_geom_ratio 0.98 --tilt_candidate_multiplier 2 --seed 42

# CUDA_VISIBLE_DEVICES=0   python main_exorl.py td_jepa walker rnd --eval_tasks stand walk run flip --tilt_temperature_start 20 --tilt_temperature_end 20  --tilt_ridge_alpha=1e-2 --tilt_init_geom_ratio 0.98 --tilt_candidate_multiplier 2 --seed 42 --tilt_beta 0.99
# python main_exorl.py td_jepa quadruped rnd  --eval_tasks stand jump roll roll_fast escape --tilt_temperature_start 20 --tilt_temperature_end 20  --tilt_ridge_alpha=1e-1 --tilt_init_geom_ratio 0.98 --tilt_candidate_multiplier 2 --seed 42
# CUDA_VISIBLE_DEVICES=5 python main_exorl.py td_jepa quadruped rnd  --eval_tasks stand jump roll roll_fast escape --seed 42
# CUDA_VISIBLE_DEVICES=7  python main_exorl.py  td_jepa jaco rnd  --eval_tasks reach_top_left reach_top_right reach_bottom_left reach_bottom_right --seed 42
# CUDA_VISIBLE_DEVICES=4 python main_exorl.py td_jepa quadruped rnd  --eval_tasks stand jump roll roll_fast escape --seed 46
# CUDA_VISIBLE_DEVICES=6  python main_exorl.py  td_jepa jaco rnd  --eval_tasks reach_top_left reach_top_right reach_bottom_left reach_bottom_right --seed 46
