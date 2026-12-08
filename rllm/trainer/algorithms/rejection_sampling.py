"""
Rejection sampling utilities for multi-trajectory workflows.

This module provides rejection sampling that works with TrajectoryGroups,
tracking episode-level correctness metrics while filtering based on reward variance.
"""

from dataclasses import dataclass, field

import numpy as np

from rllm.trainer.algorithms.config import RejectionSamplingConfig
from rllm.types import Episode, TrajectoryGroup


@dataclass
class RejectionSamplingMetrics:
    """Metrics tracked during rejection sampling."""

    # Episode-level correctness counts (for logging)
    solve_none: int = 0  # Tasks where ALL episodes are incorrect
    solve_all: int = 0  # Tasks where ALL episodes are correct
    solve_partial: int = 0  # Tasks where SOME episodes are correct

    # Group-level filtering counts
    groups_before_filter: int = 0
    groups_after_filter: int = 0
    groups_dropped_insufficient_trajs: int = 0
    groups_dropped_uniform: int = 0

    def reset(self):
        """Reset all metrics to zero."""
        self.solve_none = 0
        self.solve_all = 0
        self.solve_partial = 0
        self.groups_before_filter = 0
        self.groups_after_filter = 0
        self.groups_dropped_insufficient_trajs = 0
        self.groups_dropped_uniform = 0

    def to_dict(self, prefix: str = "batch/") -> dict:
        """Convert metrics to a dictionary for logging."""
        total_tasks = max(self.solve_none + self.solve_all + self.solve_partial, 1)

        return {
            f"{prefix}num_tasks": total_tasks,
            f"{prefix}solve_none": self.solve_none / total_tasks,
            f"{prefix}solve_all": self.solve_all / total_tasks,
            f"{prefix}solve_partial": self.solve_partial / total_tasks,
            f"{prefix}groups_before_filter": self.groups_before_filter,
            f"{prefix}groups_after_filter": self.groups_after_filter,
            f"{prefix}groups_dropped_insufficient_trajs": self.groups_dropped_insufficient_trajs,
            f"{prefix}groups_dropped_uniform": self.groups_dropped_uniform,
        }


@dataclass
class RejectionSamplingState:
    """State maintained across batches for episode-level rejection sampling."""

    # Accumulated groups waiting to be processed
    accumulated_groups: list[TrajectoryGroup] = field(default_factory=list)
    # Accumulated episodes for reference
    accumulated_episodes: list[Episode] = field(default_factory=list)
    # Running metrics across accumulation
    metrics: RejectionSamplingMetrics = field(default_factory=RejectionSamplingMetrics)

    def reset(self):
        """Reset state after a batch is processed."""
        self.accumulated_groups = []
        self.accumulated_episodes = []
        self.metrics.reset()


def update_episode_metrics(
    episodes: list[Episode],
    metrics: RejectionSamplingMetrics,
) -> None:
    """
    Update episode-level metrics (solve_none/all/partial).

    Groups episodes by task_id (extracted from episode.id) and checks if
    all/none/some episodes for each task are correct.

    Args:
        episodes: List of episodes to analyze
        metrics: Metrics object to update (in-place)
    """
    # Group episodes by task_id
    episodes_by_task: dict[str, list[Episode]] = {}
    for episode in episodes:
        if len(episode.trajectories) == 0:
            continue
        # Extract task_id from episode.id format "task_id:rollout_idx"
        task_id = episode.task_id
        if task_id not in episodes_by_task:
            episodes_by_task[task_id] = []
        episodes_by_task[task_id].append(episode)

    # Check correctness for each task
    for task_id, task_episodes in episodes_by_task.items():
        correct_mask = [ep.is_correct for ep in task_episodes]
        if all(correct_mask):
            metrics.solve_all += 1
        elif any(correct_mask):
            metrics.solve_partial += 1
        else:
            metrics.solve_none += 1


def filter_groups(
    groups: list[TrajectoryGroup],
    config: RejectionSamplingConfig,
    metrics: RejectionSamplingMetrics,
) -> tuple[list[TrajectoryGroup], list[TrajectoryGroup]]:
    """
    Filter trajectory groups based on configuration.

    Args:
        groups: List of trajectory groups to filter
        config: Rejection sampling configuration
        metrics: Metrics object to update (in-place)

    Returns:
        Tuple of (filtered groups, dropped groups)
    """
    metrics.groups_before_filter += len(groups)
    filtered, dropped = [], []

    for group in groups:
        # Check minimum trajectories
        if len(group.trajectories) < config.min_trajs_per_group:
            metrics.groups_dropped_insufficient_trajs += 1
            dropped.append(group)
            continue

        filtered.append(group)

    metrics.groups_after_filter += len(filtered)
    return filtered, dropped


def split_uniform_groups(groups: list[TrajectoryGroup]) -> tuple[list[TrajectoryGroup], list[TrajectoryGroup]]:
    """
    Split off the groups of two or more trajectories whose rewards are all equal.

    Under a mean baseline such a group has zero advantage everywhere, so it carries no gradient.
    The tolerance matches the zero-variance check of the advantage diagnostics.

    Args:
        groups: List of trajectory groups to split

    Returns:
        Tuple of (groups with reward variance or a single trajectory, uniform groups)
    """
    kept, uniform = [], []
    for group in groups:
        rewards = [traj.reward for traj in group.trajectories]
        if len(rewards) > 1 and np.std(rewards) < 1e-8:
            uniform.append(group)
        else:
            kept.append(group)
    return kept, uniform


def filter_episodes(
    episodes: list[Episode],
    dropped_groups: list[TrajectoryGroup],
) -> list[Episode]:
    """
    Filter episodes based on dropped groups.
    """
    # obtain a flattened list of trajectory uids (unique identifier)
    trajectory_uids = [traj.uid for group in dropped_groups for traj in group.trajectories]
    filtered_episodes = []
    for episode in episodes:
        filtered_trajectories = []
        for trajectory in episode.trajectories:
            if trajectory.uid in trajectory_uids:
                continue
            filtered_trajectories.append(trajectory)
        episode.trajectories = filtered_trajectories
        # Note: we still append even if the episode has no valid trajectories, this will be handled by the transform step
        filtered_episodes.append(episode)
    return filtered_episodes


def apply_rejection_sampling_and_filtering(
    episodes: list[Episode],
    groups: list[TrajectoryGroup],
    config: RejectionSamplingConfig,
    state: RejectionSamplingState,
) -> tuple[list[TrajectoryGroup], list[Episode], dict]:
    """
    Apply rejection sampling to trajectory groups and episodes.

    Args:
        episodes: List of episodes (for correctness metrics)
        groups: List of trajectory groups to filter
        config: Rejection sampling configuration
        state: State object for episode-level accumulation (required for "episode" mode)

    Returns:
        Tuple of (filtered groups, filtered episodes, metrics dictionary)
        filtered groups: list of trajectory groups that pass the rejection sampling criteria
        filtered episodes: list of episodes that pass the rejection sampling criteria
        metrics: metrics dictionary for logging
    """
    if config.mode == "group":
        raise NotImplementedError("Group-level rejection sampling is not implemented yet")

    metrics = state.metrics

    # Step 1: Filter groups and episodes based on config
    filtered_groups, dropped_groups = filter_groups(groups, config, metrics)
    filtered_episodes = filter_episodes(episodes, dropped_groups)

    # Step 2: Compute episode-level correctness metrics (always, for logging)
    update_episode_metrics(filtered_episodes, metrics)

    # Step 3: Drop zero-variance groups; after Step 2, so the solve rates still count their tasks
    if config.filter_uniform_groups:
        filtered_groups, uniform_groups = split_uniform_groups(filtered_groups)
        metrics.groups_dropped_uniform += len(uniform_groups)
        metrics.groups_after_filter -= len(uniform_groups)
        filtered_episodes = filter_episodes(filtered_episodes, uniform_groups)

    # Step 4: Apply mode-specific logic (TODO(listar2000): implement a group-level rejection sampling)
    if config.mode == "none":
        # No rejection, just return filtered groups with metrics
        return filtered_groups, filtered_episodes, metrics.to_dict()
    elif config.mode == "episode":  # Episode-level: accumulate until we have enough partial solves
        state.accumulated_groups.extend(filtered_groups)
        state.accumulated_episodes.extend(filtered_episodes)

        # Check if we have enough partial solves
        if metrics.solve_partial >= config.min_partial_solve_tasks:
            # Ready to proceed - return accumulated groups
            return state.accumulated_groups.copy(), state.accumulated_episodes.copy(), metrics.to_dict()
        else:  # Not enough - skip this batch
            return [], [], metrics.to_dict()
    else:
        raise ValueError(f"Unknown rejection sampling mode: {config.mode}")
