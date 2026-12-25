"""Per-run and per-tile stage execution context, timing, telemetry, and degradation tracking.

Stage: Core Shared Types/Frames (Execution Context & Telemetry).
Defines `DegradationEvent`, `StageDegradationError`, and `StageContext` threaded
through Stages 0–8 for timing, counts, warnings, and strict-mode error handling.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import logging
import time
from typing import Any, Dict, Iterator, List, Optional

from .config import PipelineConfig
from .frames import CoordFrames
from .types import TileSpec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DegradationEvent:
    """Structured record of a recoverable stage degradation or fallback."""

    stage: str
    reason: str
    exception_type: Optional[str] = None
    message: str = ""
    tile_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this degradation event to a JSON-safe dictionary.

        Stage: Stage 8 (Reporting — Telemetry Serialization).
        Inputs: `self` `DegradationEvent`.
        Outputs: Dict containing `stage`, `reason`, `exception_type`, `message`, and optional `tile_id`.
        """
        out: Dict[str, Any] = {
            "stage": self.stage,
            "reason": self.reason,
            "exception_type": self.exception_type,
            "message": self.message,
        }
        if self.tile_id is not None:
            out["tile_id"] = self.tile_id
        return out


class StageDegradationError(RuntimeError):
    """Raised by `StageContext.degrade()` when `config.strict` is enabled."""

    def __init__(self, event: DegradationEvent) -> None:
        """Initialize the exception with a formatted message from `event`.

        Stage: Core Shared Types/Frames (Strict-Mode Error Handling).
        Inputs: `event` `DegradationEvent` describing the failing stage, tile, and exception.
        Outputs: None; stores `self.event` and initializes `RuntimeError` message.
        """
        self.event = event
        prefix = f"[{event.stage}]"
        if event.tile_id:
            prefix = f"[{event.stage} tile={event.tile_id}]"
        detail = f"{prefix} {event.reason}"
        if event.exception_type:
            detail += f" ({event.exception_type}: {event.message})" if event.message else f" ({event.exception_type})"
        elif event.message:
            detail += f": {event.message}"
        super().__init__(detail)


@dataclass
class StageContext:
    """Shared execution context threaded through every recognition pipeline stage."""

    config: PipelineConfig = field(default_factory=PipelineConfig)
    frames: Optional[CoordFrames] = None
    timings_s: Dict[str, float] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)
    degraded: List[DegradationEvent] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    tile_spec: Optional[TileSpec] = None
    tile_timings_s: Dict[str, Dict[str, float]] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Measure wall-clock time spent in `name` and accumulate it into `self.timings_s`.

        Stage: Core Shared Types/Frames (Execution Telemetry).
        Inputs: `name` pipeline stage key string.
        Outputs: Context-manager iterator; updates `self.timings_s[name]` in place on exit.
        """
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            self.timings_s[name] = self.timings_s.get(name, 0.0) + elapsed

    def count(self, key: str, delta: int = 1) -> int:
        """Increment an integer telemetry counter and return the updated total.

        Stage: Core Shared Types/Frames (Execution Telemetry).
        Inputs: `key` counter name and integer `delta` increment (default `1`).
        Outputs: New integer counter value after updating `self.counts[key]` in place.
        """
        new_val = self.counts.get(key, 0) + int(delta)
        self.counts[key] = new_val
        return new_val

    def set_count(self, key: str, value: int) -> None:
        """Set an integer telemetry counter explicitly.

        Stage: Core Shared Types/Frames (Execution Telemetry).
        Inputs: `key` counter name and integer `value`.
        Outputs: None; mutates `self.counts[key]` in place.
        """
        self.counts[key] = int(value)

    def warn(self, message: str) -> None:
        """Record a non-fatal warning message and emit it to the module logger.

        Stage: Core Shared Types/Frames (Execution Telemetry).
        Inputs: `message` diagnostic warning string.
        Outputs: None; appends to `self.warnings` and logs via `logger.warning`.
        """
        self.warnings.append(message)
        if self.tile_spec is not None:
            logger.warning("recognition [tile=%s]: %s", self.tile_spec.tile_id, message)
        else:
            logger.warning("recognition: %s", message)

    def degrade(
        self,
        stage: str,
        reason: str,
        exc: Optional[BaseException] = None,
    ) -> DegradationEvent:
        """Log and record a stage degradation event, raising in strict mode.

        Stage: Core Shared Types/Frames (Execution Telemetry & Fault Tolerance).
        Inputs: `stage` name, `reason` summary string, and optional caught `exc`.
        Outputs: Created `DegradationEvent` appended to `self.degraded`; raises `StageDegradationError` if `config.strict` is `True`.
        """
        event = DegradationEvent(
            stage=stage,
            reason=reason,
            exception_type=type(exc).__name__ if exc is not None else None,
            message=str(exc) if exc is not None else "",
            tile_id=self.tile_spec.tile_id if self.tile_spec is not None else None,
        )
        self.degraded.append(event)
        tile_suffix = f" [tile={event.tile_id}]" if event.tile_id else ""
        if exc is not None:
            logger.warning(
                "Stage degradation in %s%s (%s): %s: %s",
                stage,
                tile_suffix,
                reason,
                event.exception_type,
                event.message,
                exc_info=(type(exc), exc, exc.__traceback__),
            )
        else:
            logger.warning("Stage degradation in %s%s: %s", stage, tile_suffix, reason)

        if self.config.strict:
            if exc is not None:
                raise StageDegradationError(event) from exc
            raise StageDegradationError(event)
        return event

    def for_tile(self, tile_spec: TileSpec) -> "StageContext":
        """Create an isolated child `StageContext` for executing one tile.

        Stage: Stage 0 (Tiling — Worker Context Isolation).
        Inputs: `tile_spec` `TileSpec` defining the tile's `TileFrame` in `orig_px`.
        Outputs: New child `StageContext` with tile-local `CoordFrames` and `config.for_tile()`.
        """
        tf = tile_spec.frame
        parent_frames = self.frames
        tile_frames = CoordFrames(
            native_w=tf.w,
            native_h=tf.h,
            resize_scale=tf.resize_scale,
            grid_scale=parent_frames.grid_scale if parent_frames is not None else self.config.grid_scale,
            grid_offset_x=(
                parent_frames.grid_offset_x if parent_frames is not None else float(self.config.grid_offset)
            ),
            grid_offset_y=(
                parent_frames.grid_offset_y if parent_frames is not None else float(self.config.grid_offset)
            ),
            grid_step=parent_frames.grid_step if parent_frames is not None else self.config.grid_step,
            crop_x0=tf.native_origin_x,
            crop_y0=tf.native_origin_y,
            page_rotation_deg=parent_frames.page_rotation_deg if parent_frames is not None else 0,
        )
        return StageContext(
            config=self.config.for_tile(),
            frames=tile_frames,
            tile_spec=tile_spec,
        )

    def merge_child(self, child_ctx: "StageContext") -> None:
        """Aggregate timings, counts, degradations, and warnings from a child tile context.

        Stage: Stage 0 (Tiling — Worker Telemetry Reduction).
        Inputs: `child_ctx` finished per-tile `StageContext`.
        Outputs: None; merges child timings, counts, degradations, and warnings into `self` in place.
        """
        for stage_name, dt in child_ctx.timings_s.items():
            self.timings_s[stage_name] = self.timings_s.get(stage_name, 0.0) + float(dt)
        if child_ctx.tile_spec is not None and child_ctx.timings_s:
            self.tile_timings_s[child_ctx.tile_spec.tile_id] = dict(child_ctx.timings_s)
        for key, val in child_ctx.counts.items():
            self.counts[key] = self.counts.get(key, 0) + int(val)
        child_tid = child_ctx.tile_spec.tile_id if child_ctx.tile_spec is not None else None
        for ev in child_ctx.degraded:
            if ev.tile_id is None and child_tid is not None:
                self.degraded.append(replace(ev, tile_id=child_tid))
            else:
                self.degraded.append(ev)
        self.warnings.extend(child_ctx.warnings)

    def to_meta_dict(self) -> Dict[str, Any]:
        """Serialize context configuration and telemetry into a JSON-safe summary.

        Stage: Stage 8 (Reporting — Telemetry Serialization).
        Inputs: `self` `StageContext`.
        Outputs: Dict containing `config`, rounded `stage_timings_s`, `counts`, `degraded`, and `warnings`.
        """
        return {
            "config": self.config.to_meta_dict(),
            "stage_timings_s": {k: round(v, 4) for k, v in self.timings_s.items()},
            "counts": dict(self.counts),
            "degraded": [ev.to_dict() for ev in self.degraded],
            "warnings": list(self.warnings),
        }


__all__ = [
    "DegradationEvent",
    "StageContext",
    "StageDegradationError",
]
