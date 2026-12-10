"""Format Mark feedback and record fit timings."""

from __future__ import annotations

from datetime import datetime

from cloudet.core.array_backend import (
    cupy_unavailable_reason,
    device_name,
    resolve_compute_backend,
)


class MarkFeedback:
    """Format diagnostics from the open scan and its compute settings."""

    def __init__(self, state):
        self.state = state

    def _compute_status_suffix(self) -> str:
        try:
            resolved = resolve_compute_backend(self.state.settings.detection.compute_backend)
        except ImportError as e:
            return f"compute: error ({e})"
        if resolved == "cupy":
            name = device_name() or "CUDA"
            return f"compute: cupy ({name})"
        reason = cupy_unavailable_reason()
        if reason and self.state.settings.detection.compute_backend in ("auto", "cupy"):
            short = reason.splitlines()[0]
            if len(short) > 80:
                short = short[:77] + "..."
            return f"compute: numpy ({short})"
        return "compute: numpy"

    def _frame_status_text(self) -> str:
        fr = self.state.view_frame
        if fr is None:
            return "frame: survey"
        axis = fr.axis_id or "?"
        origin = fr.origin_id or "?"
        extra = ", flip" if fr.flip_z else ""
        if fr.yaw_id and fr.yaw_to:
            tag = "n:" if fr.yaw_kind == "plane" else ""
            extra += f", {tag}{fr.yaw_id}→{fr.yaw_to.upper()}"
        return f"frame: aligned ({axis}, {origin}{extra})"

    def ready_text(self) -> str:
        ready = "Ready"
        ready += f"  |  {self._compute_status_suffix()}"
        ready += f"  |  {self._frame_status_text()}"
        if self.state.vtk_log_path is not None:
            ready += f"  |  VTK messages -> {self.state.vtk_log_path}"
        ready += f"  |  fit timing -> {self.state.fit_log_path}"
        return ready

    def append_fit_log(self, message: str) -> None:
        """Append one line to project ``fit.log`` (fit timings and breakdown)."""
        try:
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(self.state.fit_log_path, "a", encoding="utf-8") as f:
                f.write(f"{stamp}  {message}\n")
        except OSError:
            pass

    def _format_fit_log_line(self, timing: dict, *, kind: str = "fit") -> str:
        plane_bits = " | ".join(
            f"p{p['plane_index']}:{p['status']} n={p['n_points']:,} "
            f"mad={p['mad_sigma_mm'] * 1e3:.0f}um"
            + (" BIMODAL" if p.get("bimodal") else "")
            for p in timing.get("planes") or []
        )
        mode = "multi" if timing.get("multi") else "single"
        parts = [
            f"{kind}  {timing['group']}  n_pts={timing['n_pts']:,}  "
            f"compute={timing['compute']}  ransac={timing.get('ransac_backend', '?')}  "
            f"mode={mode}",
        ]
        if timing.get("depth_s") is not None:
            parts.append(f"depth={timing['depth_s']:.3f}s")
        if timing.get("pick_s") is not None:
            parts.append(f"pick={timing['pick_s']:.3f}s")
        detail = timing.get("pick_detail") or {}
        if detail:
            parts.append(
                "pick_detail="
                + ",".join(
                    f"{k}={detail[k]:.3f}s"
                    for k in (
                        "neighbor_s",
                        "grid_build_s",
                        "neighbor_query_s",
                        "local_fit_s",
                        "progressive_s",
                        "accumulate_s",
                        "accumulate_dist_s",
                        "accumulate_lsq_s",
                        "accumulate_connect_s",
                    )
                    if k in detail
                )
            )
            if "n_candidates" in detail:
                parts.append(f"n_candidates={detail['n_candidates']:,}")
            if "n_neighbors" in detail:
                parts.append(f"n_neighbors={detail['n_neighbors']:,}")
        parts.append(f"fit={timing['fit_s']:.3f}s")
        parts.append(f"uv={timing['uv_s']:.3f}s")
        if timing.get("post_s") is not None:
            parts.append(f"post={timing['post_s']:.3f}s")
        if timing.get("wall_s") is not None:
            parts.append(f"wall={timing['wall_s']:.3f}s")
        else:
            parts.append(f"total={timing['total_s']:.3f}s")
        parts.append(plane_bits)
        return "  ".join(parts)

    def fit_timing_status(self, timing: dict) -> str:
        if timing.get("wall_s") is not None:
            bits = []
            if timing.get("depth_s") is not None and timing["depth_s"] > 0.005:
                bits.append(f"depth {timing['depth_s']:.2f}s")
            if timing.get("pick_s") is not None:
                bits.append(f"pick {timing['pick_s']:.2f}s")
            bits.append(f"fit {timing['fit_s']:.2f}s")
            bits.append(f"uv {timing['uv_s']:.2f}s")
            if timing.get("post_s") is not None:
                bits.append(f"ui {timing['post_s']:.2f}s")
            return " + ".join(bits) + f" = {timing['wall_s']:.2f}s"
        return (
            f"fit {timing['fit_s']:.2f}s + uv {timing['uv_s']:.2f}s "
            f"= {timing['total_s']:.2f}s"
        )

    def log_fit_timing(self, timing: dict, *, kind: str = "fit") -> None:
        self.append_fit_log(self._format_fit_log_line(timing, kind=kind))
