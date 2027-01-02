"""One per-task volume policy for the standalone CLI and the shared X1 site."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from time import sleep

from .controller import PourProfile
from .integration import (
    AdaptivePourConfig,
    AdaptivePourController,
    VolumeAngleSearchConfig,
    VolumeAngleSearcher,
)
from .source_level import FixedStartAnglePlanner


def add_policy_arguments(pour: ArgumentParser) -> None:
    pour.add_argument("--start-angle", type=float, default=20.0)
    pour.add_argument("--angle-step", type=float, default=1.0)
    pour.add_argument("--max-angle", type=float, default=35.0)
    pour.add_argument("--probe-hold", type=float, default=0.2)
    pour.add_argument("--probe-settle", type=float, default=2.0)
    pour.add_argument("--no-change-angle-step", type=float, default=0.1)
    pour.add_argument("--no-change-delta-ml", type=float, default=0.0)
    pour.add_argument("--volume-delta-ml", type=float, default=0.5)
    pour.add_argument(
        "--empty-baseline-zero", action="store_true",
        help="treat below_range or unreadable/meniscus_not_visible as 0 mL at empty baseline",
    )
    pour.add_argument("--volume-read-retries", type=int, default=2)
    pour.add_argument("--volume-poll-interval", type=float, default=0.5)
    pour.add_argument(
        "--motion-time", type=float, default=3.0,
        help="seconds for each tilt and return trajectory",
    )
    pour.add_argument("--max-attempts", type=int, default=VolumeAngleSearchConfig.max_attempts)
    pour.add_argument("--max-pour-attempts", type=int, default=AdaptivePourConfig.max_attempts)


def policy_config(args: Namespace) -> AdaptivePourConfig:
    return AdaptivePourConfig(
        no_change_angle_step_deg=args.no_change_angle_step,
        no_change_delta_ml=args.no_change_delta_ml,
        max_angle_deg=args.max_angle,
        max_attempts=args.max_pour_attempts,
        tolerate_pulse_regression=args.onset_mode == "volume",
    )


def formal_config(planner: FixedStartAnglePlanner, probe: PourProfile,
                  config: AdaptivePourConfig) -> AdaptivePourConfig:
    # The onset planner updates the bound profiles in place after detecting flow.
    profiles = {level: replace(profile, motion_s=probe.motion_s)
                for level, profile in config.profiles.items()}
    return replace(config, profiles=planner.formal_profiles(profiles), max_angle_deg=planner.max_angle_deg)


@dataclass(frozen=True)
class VolumePlan:
    planner: FixedStartAnglePlanner
    probe: PourProfile
    search: VolumeAngleSearchConfig
    config: AdaptivePourConfig

    @classmethod
    def from_args(cls, args: Namespace) -> VolumePlan:
        planner = FixedStartAnglePlanner(args.start_angle, args.angle_step, args.max_angle)
        return cls(
            planner,
            PourProfile(args.start_angle, args.probe_hold, args.motion_time),
            VolumeAngleSearchConfig(
                detectable_delta_ml=args.volume_delta_ml,
                max_attempts=args.max_attempts,
                read_retries=args.volume_read_retries,
                settle_s=args.probe_settle,
                poll_interval_s=args.volume_poll_interval,
                empty_baseline_zero=args.empty_baseline_zero,
            ),
            policy_config(args),
        )

    @classmethod
    def round_trip(cls) -> VolumePlan:
        parser = ArgumentParser(exit_on_error=False)
        add_policy_arguments(parser)
        parser.set_defaults(onset_mode="volume")
        options = Path(__file__).with_name("round_trip.args").read_text(encoding="utf-8")
        args, unknown = parser.parse_known_args(options.split())
        if unknown:
            raise ValueError(f"Unknown round-trip pour options: {unknown}")
        return cls.from_args(args)

    def build(self, progress: Callable[[str], None], *,
              sleep_fn: Callable[[float], None] = sleep) -> AdaptivePourController:
        search = replace(self.search, max_attempts=min(self.search.max_attempts, self.config.max_attempts))
        searcher = VolumeAngleSearcher(
            self.planner, self.probe, search, sleep_fn=sleep_fn, progress=progress,
        )
        return AdaptivePourController(
            formal_config(self.planner, self.probe, self.config),
            onset_searcher=searcher, progress=progress, sleep_fn=sleep_fn,
        )
