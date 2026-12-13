"""Gradio front end. It calls the local pipeline, not the network, and caps the upload."""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr

from recon3d.api import _resize_with_prior
from recon3d.pipeline import run_reconstruction
from recon3d.plyio import write_ply
from recon3d.savings import DISCLAIMER, estimate_cost
from recon3d.seed import seed_everything


def _reconstruct(files, feature):
    if not files:
        return "Upload at least two images.", None
    images = []
    matrices = []
    for file in files[:6]:
        import cv2

        bgr = cv2.imread(file)
        if bgr is None:
            continue
        bgr, k_matrix = _resize_with_prior(bgr, 320, None)
        images.append(bgr)
        matrices.append(k_matrix)
    if len(images) < 2:
        return "Need two readable images.", None
    seed_everything(0)
    result = run_reconstruction(
        images,
        matrices,
        feature=feature,
        method="plane_sweep",
        max_keypoints=800,
        n_depths=16,
        voxel=0.02,
        stride=3,
    )
    text = (
        f"Registered {result['sfm']['n_registered']} / {len(images)} cameras. "
        f"Sparse points {result['sparse_count']}. Dense points {len(result['points'])}. "
        f"Median reprojection {result['sfm']['reproj_median_px']} px. "
        f"{result['timings']['total_s']:.1f} s. "
        "Scale is arbitrary: the focal length is a prior, and there is no laser scan here."
    )
    preview = None
    if len(result["points"]):
        path = Path("outputs/demo/upload.ply")
        write_ply(path, result["points"], result["colors"], comment="gradio upload")
        # A flat scatter is enough for the widget; the orbit viewer is docs/viewer.html.
        preview = _scatter(result["points"], result["colors"])
    return text, preview


def _scatter(points, colors):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(5, 4))
    ax = fig.add_subplot(111, projection="3d")
    step = max(1, len(points) // 4000)
    cols = None if colors is None else colors[::step] / 255.0
    ax.scatter(points[::step, 0], points[::step, 1], points[::step, 2], c=cols, s=1)
    ax.set_axis_off()
    fig.tight_layout()
    path = Path("outputs/demo/scatter.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def _savings(parts, shifts, minutes, wage):
    summary = Path(os.environ.get("RECON_SUMMARY", "results/summary.json"))
    if not summary.is_file():
        return "results/summary.json is not here, so there is no measured time to multiply."
    try:
        estimate = estimate_cost(
            summary_path=summary,
            parts_per_shift=float(parts),
            shifts_per_year=float(shifts),
            manual_minutes_per_part=float(minutes),
            wage_usd_per_hour=float(wage),
        )
    except ValueError as exc:
        return str(exc)
    return (
        f"{DISCLAIMER}\n\n"
        f"Measured reconstruct {estimate['measured']['reconstruct_s']:.2f} s, "
        f"inspect {estimate['measured']['inspect_s']:.2f} s.\n"
        f"Estimated labor USD/year: {estimate['estimated_labor_usd_per_year']:.0f}."
    )


def build():
    with gr.Blocks(title="Multi-view inspection") as demo:
        gr.Markdown(
            "# Multi-view reconstruction\n"
            "CPU plane-sweep on the images you upload, capped at 6 images and 320 px. "
            "The published ETH3D numbers are in the README, not in this form."
        )
        with gr.Row():
            files = gr.File(file_count="multiple", label="Images")
            feature = gr.Radio(["sift", "akaze"], value="sift", label="Features")
        go = gr.Button("Reconstruct")
        text = gr.Textbox(label="Result", lines=4)
        image = gr.Image(label="Sparse preview")
        go.click(_reconstruct, [files, feature], [text, image])
        gr.Markdown("## Time calculator\n" + DISCLAIMER)
        with gr.Row():
            parts = gr.Number(value=40, label="Parts per shift")
            shifts = gr.Number(value=250, label="Shifts per year")
            minutes = gr.Number(value=20, label="Manual minutes per part")
            wage = gr.Number(value=35, label="Wage USD per hour")
        calc = gr.Button("Multiply")
        out = gr.Textbox(label="Estimate", lines=5)
        calc.click(_savings, [parts, shifts, minutes, wage], out)
    return demo


def main() -> None:
    build().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
    )


if __name__ == "__main__":
    main()
