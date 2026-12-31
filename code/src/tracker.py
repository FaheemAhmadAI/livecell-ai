"""Simple centroid tracker with Hungarian matching and mitosis detection."""
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
    from scipy import ndimage as ndi
except ImportError:
    linear_sum_assignment = None


def centroids_from_labels(labels):
    """labels: 2D array, 0 background, 1..N cells. Returns list of (id, y, x, area)."""
    out = []
    for cell_id in range(1, int(labels.max()) + 1):
        ys, xs = np.where(labels == cell_id)
        if len(ys) == 0:
            continue
        out.append((cell_id, float(ys.mean()), float(xs.mean()), len(ys)))
    return out


class Tracker:
    def __init__(self, max_distance=20, max_gap=3, min_track_length=5):
        self.max_distance = max_distance
        self.max_gap = max_gap
        self.min_track_length = min_track_length
        self.next_id = 1
        self.tracks = {}  # track_id -> dict with last centroid, last frame, history, parent
        self.mitosis_events = []  # list of dicts

    def update(self, labels, frame_idx):
        cents = centroids_from_labels(labels)
        if not cents:
            return {}
        # Active tracks: last seen within max_gap
        active_ids = [tid for tid, t in self.tracks.items() if frame_idx - t["last_frame"] <= self.max_gap]
        if not active_ids:
            mapping = {}
            for _, y, x, area in cents:
                tid = self.next_id; self.next_id += 1
                self.tracks[tid] = {"last_y": y, "last_x": x, "last_frame": frame_idx, "history": [(frame_idx, y, x)], "parent": None}
                mapping[tid] = (y, x)
            return mapping
        # Cost matrix
        active_cents = np.array([[self.tracks[tid]["last_y"], self.tracks[tid]["last_x"]] for tid in active_ids])
        det_cents = np.array([[y, x] for _, y, x, _ in cents])
        cost = np.linalg.norm(active_cents[:, None, :] - det_cents[None, :, :], axis=2)
        row, col = linear_sum_assignment(cost)
        assigned_tracks = set()
        assigned_dets = set()
        mapping = {}
        # Mitosis check: one track close to two detections
        # Simple version: if a track has two detections within 25 px, record mitosis
        for r, c in zip(row, col):
            if cost[r, c] < self.max_distance:
                tid = active_ids[r]
                y, x = det_cents[c]
                self.tracks[tid]["last_y"] = y; self.tracks[tid]["last_x"] = x; self.tracks[tid]["last_frame"] = frame_idx
                self.tracks[tid]["history"].append((frame_idx, y, x))
                mapping[tid] = (y, x)
                assigned_tracks.add(r); assigned_dets.add(c)
        # Check for mitosis: unassigned detections close to an assigned track
        for c_idx, (_, y, x, _) in enumerate(cents):
            if c_idx in assigned_dets:
                continue
            # Find nearest active track
            for r_idx, tid in enumerate(active_ids):
                if r_idx in assigned_tracks:
                    ty = self.tracks[tid]["last_y"]; tx = self.tracks[tid]["last_x"]
                    dist = float(np.hypot(y - ty, x - tx))
                    if dist < 25:
                        # Mitosis: parent track ends, child track starts
                        self.mitosis_events.append({"parent": tid, "frame": frame_idx, "child_y": y, "child_x": x})
                        break
        # New tracks for unassigned detections
        for c_idx, (_, y, x, _) in enumerate(cents):
            if c_idx not in assigned_dets:
                tid = self.next_id; self.next_id += 1
                self.tracks[tid] = {"last_y": y, "last_x": x, "last_frame": frame_idx, "history": [(frame_idx, y, x)], "parent": None}
                mapping[tid] = (y, x)
        return mapping

    def get_tracks(self):
        return {tid: t for tid, t in self.tracks.items() if len(t["history"]) >= self.min_track_length}

    def division_count(self):
        return len(self.mitosis_events)
