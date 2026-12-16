import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple


def _norm_label(text: str) -> str:
    return text.strip().lower().replace(' ', '_').replace('-', '_')


class SemanticMemory:
    """Persistent semantic memory storing landmarks, deduplicated survivors, routes, and clues."""

    def __init__(self, survivor_merge_radius: float = 1.5, landmark_merge_radius: float = 1.6) -> None:
        self.survivor_merge_radius = survivor_merge_radius
        self.landmark_merge_radius = landmark_merge_radius
        self.rescue_base: Optional[Dict[str, float]] = None
        self.landmarks: Dict[str, Dict[str, Any]] = {}
        self.survivors: List[Dict[str, Any]] = []
        self.explored_waypoints: List[Dict[str, float]] = []
        self.blocked_routes: List[Dict[str, Any]] = []
        self.pending_clues: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self._next_survivor_id: int = 1

    def log_event(self, text: str, elapsed_sec: float) -> None:
        if self.events and self.events[-1]['text'] == text:
            return
        self.events.append({
            'elapsed_sec': round(float(elapsed_sec), 1),
            'text': text,
        })
        if len(self.events) > 80:
            self.events = self.events[-80:]

    def set_rescue_base(self, x: float, y: float) -> None:
        if self.rescue_base is None:
            self.rescue_base = {'x': round(float(x), 3), 'y': round(float(y), 3)}

    def record_explored_waypoint(self, x: float, y: float, min_step: float = 1.0) -> None:
        if self.explored_waypoints:
            last = self.explored_waypoints[-1]
            if math.hypot(x - last['x'], y - last['y']) < min_step:
                return
        self.explored_waypoints.append({
            'x': round(float(x), 3),
            'y': round(float(y), 3),
            'timestamp': round(time.time(), 2),
        })

    def record_landmark(self, label: str, x: float, y: float, confidence: float, source: str) -> str:
        base = _norm_label(label)
        for key, lm in self.landmarks.items():
            if key == base or key.startswith(f'{base}_'):
                if math.hypot(x - lm['x'], y - lm['y']) <= self.landmark_merge_radius * 2.0:
                    n = lm['observations']
                    lm['x'] = round((lm['x'] * n + x) / (n + 1), 3)
                    lm['y'] = round((lm['y'] * n + y) / (n + 1), 3)
                    lm['observations'] = n + 1
                    lm['confidence'] = round(max(lm['confidence'], confidence), 3)
                    return key

        key = base if base not in self.landmarks else f'{base}_{len(self.landmarks) + 1}'
        self.landmarks[key] = {
            'label': key,
            'x': round(float(x), 3),
            'y': round(float(y), 3),
            'confidence': round(float(confidence), 3),
            'source': source,
            'observations': 1,
            'first_seen': round(time.time(), 2),
        }
        return key

    def record_survivor(self, x: float, y: float, confidence: float, source: str) -> Tuple[str, bool]:
        """Reconcile repeated observations so the same survivor is never counted twice."""
        for surv in self.survivors:
            if math.hypot(x - surv['x'], y - surv['y']) <= self.survivor_merge_radius:
                n = surv['observations']
                surv['x'] = round((surv['x'] * n + x) / (n + 1), 3)
                surv['y'] = round((surv['y'] * n + y) / (n + 1), 3)
                surv['observations'] = n + 1
                surv['confidence'] = round(max(surv['confidence'], confidence), 3)
                mods = surv.setdefault('modalities', [surv.get('source', source), 'lidar_scan'])
                if source not in mods:
                    mods.append(source)
                if surv['observations'] >= 2 or len(mods) >= 3:
                    surv['verification'] = 'verified'
                return surv['id'], False

        sid = f'survivor_{self._next_survivor_id}'
        self._next_survivor_id += 1
        self.survivors.append({
            'id': sid,
            'x': round(float(x), 3),
            'y': round(float(y), 3),
            'confidence': round(float(confidence), 3),
            'source': source,
            'modalities': [source, 'lidar_scan'],
            'severity': 'CRITICAL',
            'verification': 'candidate',
            'observations': 1,
            'status': 'detected',
            'hint': None,
            'cooldown_until': 0.0,
            'first_seen': round(time.time(), 2),
        })
        return sid, True

    def get_next_unrescued_survivor(self) -> Optional[Dict[str, Any]]:
        now = time.time()
        for surv in self.survivors:
            confirmed_obs = surv.get('observations', 1) >= 2 or surv.get('source') == 'yolo'
            if (
                surv['status'] == 'detected'
                and confirmed_obs
                and now >= float(surv.get('cooldown_until', 0.0))
            ):
                return surv
        return None

    def set_survivor_cooldown(self, survivor_id: str, seconds: float = 25.0) -> None:
        for surv in self.survivors:
            if surv['id'] == survivor_id:
                surv['cooldown_until'] = time.time() + seconds
                break

    def reject_false_survivor(self, survivor_id: str) -> None:
        for i, surv in enumerate(self.survivors):
            if surv['id'] == survivor_id:
                if surv['observations'] <= 3:
                    self.survivors.pop(i)
                else:
                    surv['cooldown_until'] = time.time() + 30.0
                break

    def prune_stale_candidates(self, max_age_sec: float = 12.0, now_ts: Optional[float] = None) -> int:
        """Drop transient 1-observation doorway/hallucination candidates not re-observed within max_age_sec."""
        now = time.time() if now_ts is None else float(now_ts)
        before = len(self.survivors)
        self.survivors = [
            s for s in self.survivors
            if s.get('status') == 'rescued'
            or s.get('verification') == 'verified'
            or s.get('observations', 1) >= 2
            or (now - float(s.get('first_seen', now))) <= max_age_sec
        ]
        stale_lms = [
            k for k, lm in self.landmarks.items()
            if lm.get('source') == 'yolo'
            and lm.get('observations', 1) < 2
            and (now - float(lm.get('first_seen', now))) > max_age_sec
        ]
        for k in stale_lms:
            self.landmarks.pop(k, None)
        return before - len(self.survivors)

    def mark_survivor_rescued(self, survivor_id: str, hint: Optional[Dict[str, Any]]) -> None:
        for surv in self.survivors:
            if surv['id'] == survivor_id:
                surv['status'] = 'rescued'
                surv['verification'] = 'verified'
                surv['rescued_at'] = round(time.time(), 2)
                surv['hint'] = hint
                break
        if hint and hint.get('landmark'):
            self.add_clue(
                landmark=str(hint['landmark']),
                relation=str(hint.get('relation', 'near')),
                text=str(hint.get('text', '')),
            )

    def add_clue(self, landmark: str, relation: str, text: str) -> None:
        lm_norm = _norm_label(landmark)
        for c in self.pending_clues:
            if c['landmark'] == lm_norm and not c['resolved']:
                return
        self.pending_clues.append({
            'landmark': lm_norm,
            'relation': relation,
            'text': text,
            'resolved': False,
            'received_at': round(time.time(), 2),
        })

    def get_actionable_clue(self) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """Return first unresolved clue whose referenced landmark is already mapped."""
        for clue in self.pending_clues:
            if clue['resolved']:
                continue
            lm = self.find_landmark(clue['landmark'])
            if lm is not None:
                return clue, lm
        return None

    def mark_clue_resolved(self, landmark: str) -> None:
        lm_norm = _norm_label(landmark)
        for clue in self.pending_clues:
            if clue['landmark'] == lm_norm:
                clue['resolved'] = True
                clue['resolved_at'] = round(time.time(), 2)

    def find_landmark(self, query: str) -> Optional[Dict[str, Any]]:
        q = _norm_label(query)
        if q in self.landmarks:
            return self.landmarks[q]
        for key, lm in self.landmarks.items():
            if q in key or key in q:
                return lm
        return None

    def record_blocked_route(self, x: float, y: float, reason: str) -> None:
        for blk in self.blocked_routes:
            if math.hypot(x - blk['x'], y - blk['y']) <= 1.0:
                return
        self.blocked_routes.append({
            'x': round(float(x), 3),
            'y': round(float(y), 3),
            'reason': reason,
            'timestamp': round(time.time(), 2),
        })

    def to_dict(self) -> Dict[str, Any]:
        rescued_count = sum(1 for s in self.survivors if s['status'] == 'rescued')
        verified_detected = sum(
            1 for s in self.survivors
            if s['status'] == 'rescued' or s.get('verification') == 'verified' or s.get('observations', 1) >= 2
        )
        return {
            'rescue_base': self.rescue_base,
            'summary': {
                'total_survivors_detected': verified_detected,
                'total_survivors_rescued': rescued_count,
                'unverified_candidates': len(self.survivors) - verified_detected,
                'landmarks_mapped': len(self.landmarks),
                'blocked_routes_logged': len(self.blocked_routes),
                'pending_clues_unresolved': sum(1 for c in self.pending_clues if not c['resolved']),
            },
            'landmarks': self.landmarks,
            'survivors': self.survivors,
            'pending_clues': self.pending_clues,
            'blocked_routes': self.blocked_routes,
            'events': self.events,
            'explored_waypoints_count': len(self.explored_waypoints),
            'explored_waypoints': self.explored_waypoints,
        }

    def save(self, output_dir: str, filename: str = 'semantic_memory.json') -> str:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, filename)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    def load(self, output_dir: str, filename: str = 'semantic_memory.json') -> bool:
        """Restore persisted landmarks, survivors, clues, routes, and events from disk."""
        path = os.path.join(output_dir, filename)
        if not os.path.exists(path):
            return False
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return False
            self.rescue_base = data.get('rescue_base', self.rescue_base)
            self.landmarks = dict(data.get('landmarks') or {})
            self.survivors = list(data.get('survivors') or [])
            self.pending_clues = list(data.get('pending_clues') or [])
            self.blocked_routes = list(data.get('blocked_routes') or [])
            self.explored_waypoints = list(data.get('explored_waypoints') or [])
            self.events = list(data.get('events') or [])
            max_id = 0
            for surv in self.survivors:
                sid = str(surv.get('id', ''))
                if sid.startswith('survivor_'):
                    try:
                        max_id = max(max_id, int(sid.split('_', 1)[1]))
                    except ValueError:
                        pass
            self._next_survivor_id = max(1, max_id + 1)
            return True
        except Exception:
            return False
