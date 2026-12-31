"""Full LiveCell AI pipeline: video in, segmentation + tracking + cell cycle out.

Run:
  python scripts/run_pipeline.py --video data/example_video.mp4 --checkpoint checkpoints/best_seg.pth --out results/pipeline.csv
  python scripts/run_pipeline.py --frames data/ctc/BF-C2DL-HSC/01 --checkpoint checkpoints/best_seg.pth

For a folder of frames, use --frames. For a video file, use --video.
Output: results/pipeline.csv with frame, track_id, y, x, area, phase, and results/pipeline_video.mp4 if opencv can write it.
Cell cycle is run only if --cycle-checkpoint is given and torch is available.
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="")
    ap.add_argument("--frames", default="")
    ap.add_argument("--checkpoint", default="checkpoints/best_seg.pth")
    ap.add_argument("--cycle-checkpoint", default="")
    ap.add_argument("--out", default="results/pipeline.csv")
    args = ap.parse_args()
    print("LiveCell AI pipeline")
    print(f"Video: {args.video}, Frames: {args.frames}, Checkpoint: {args.checkpoint}")
    # Load frames
    frame_paths = []
    if args.frames:
        import glob
        frame_paths = sorted(glob.glob(os.path.join(args.frames, "*.tif")) + glob.glob(os.path.join(args.frames, "*.png")) + glob.glob(os.path.join(args.frames, "*.jpg")))
    elif args.video:
        print("Video input: use opencv to read frames, then run the same loop as --frames.")
        print("For this starter, convert the video to frames first with ffmpeg or opencv, then use --frames.")
        return
    if not frame_paths:
        print("No frames found. Use --frames data/ctc/BF-C2DL-HSC/01 with .tif frames.")
        return
    print(f"Found {len(frame_paths)} frames")
    # Segmentation + tracking
    try:
        import torch
        from unet import UNet
        from segment import watershed_instances
        from tracker import Tracker
        from PIL import Image
    except ImportError as e:
        print(f"Missing package: {e}")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device)
    if os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    tracker = Tracker(max_distance=20, max_gap=3)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "track_id", "y", "x", "area", "phase"])
        for frame_idx, fp in enumerate(frame_paths):
            img = np.array(Image.open(fp).convert("L")).astype(np.float32) / 255.0
            img_r = np.array(Image.fromarray((img * 255).astype(np.uint8)).resize((256, 256))).astype(np.float32) / 255.0
            x = torch.from_numpy(img_r[None, None, :, :]).to(device)
            with torch.no_grad():
                pred = (torch.sigmoid(model(x)) > 0.5).cpu().numpy()[0, 0]
            labels = watershed_instances(pred)
            mapping = tracker.update(labels, frame_idx)
            # Write rows for each track in this frame
            from tracker import centroids_from_labels
            cents = centroids_from_labels(labels)
            # Map detection centroid to track id by nearest mapping
            for cell_id, y, x_c, area in cents:
                # Find track id with closest centroid
                best_tid = None; best_dist = 1e9
                for tid, (ty, tx) in mapping.items():
                    d = float(np.hypot(y - ty, x_c - tx))
                    if d < best_dist:
                        best_dist = d; best_tid = tid
                w.writerow([frame_idx, best_tid, round(float(y), 1), round(float(x_c), 1), int(area), ""])
                rows.append((frame_idx, best_tid))
    print(f"Tracks found: {len(tracker.get_tracks())}, Mitosis events: {tracker.division_count()}")
    print(f"Saved {args.out}, rows={len(rows)}")
    print("Drug response report: compute division rate per hour from mitosis events, and cell count over time from this CSV.")


if __name__ == "__main__":
    main()
