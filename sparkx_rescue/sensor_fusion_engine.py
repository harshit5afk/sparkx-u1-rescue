import math
import time
from typing import Any, Dict, List, Optional


PRIMARY_WEIGHTS: Dict[str, float] = {
    'yolo': 0.55,
    'opencv': 0.42,
    'lidar_scan': 0.15,
    'virtual_thermal': 0.38,
    'virtual_acoustic': 0.25,
    'virtual_seismic': 0.26,
}


class SensorFusionEngine:
    """Multi-modal hypothesis tracker fusing Vision, LiDAR, Thermal, Acoustic, and Seismic cues."""

    def __init__(self, cluster_radius_m: float = 1.6, stale_sec: float = 45.0) -> None:
        self.cluster_radius_m = cluster_radius_m
        self.stale_sec = stale_sec
        self.hypotheses: List[Dict[str, Any]] = []
        self._next_id: int = 1
        self.latest_co2_ppm: float = 420.0
        self.night_mode: bool = False

    def update_co2(self, co2_ppm: float) -> None:
        """Store supplementary CO2 reading; never creates or verifies a survivor independently."""
        self.latest_co2_ppm = float(co2_ppm)

    def add_observation(
        self,
        x: float,
        y: float,
        modality: str,
        raw_conf: float,
        now_ts: Optional[float] = None,
        reliable: bool = True,
    ) -> Optional[str]:
        if modality not in PRIMARY_WEIGHTS:
            return None
        ts = time.time() if now_ts is None else float(now_ts)
        eff_conf = max(0.0, min(1.0, float(raw_conf)))
        if not reliable:
            if modality == 'virtual_seismic':
                return None  # Seismic requires stationary ground coupling
            eff_conf *= 0.45

        target = None
        for h in self.hypotheses:
            if math.hypot(x - h['x'], y - h['y']) <= self.cluster_radius_m:
                target = h
                break

        if target is None:
            hid = f'fused_{self._next_id}'
            self._next_id += 1
            target = {
                'id': hid,
                'x': round(float(x), 3),
                'y': round(float(y), 3),
                'observations': 0,
                'modalities': {},
                'verified_sticky': False,
                'first_seen': round(ts, 2),
                'last_seen': round(ts, 2),
            }
            self.hypotheses.append(target)

        n = target['observations']
        target['x'] = round((target['x'] * n + float(x)) / (n + 1), 3)
        target['y'] = round((target['y'] * n + float(y)) / (n + 1), 3)
        target['observations'] = n + 1
        target['last_seen'] = round(ts, 2)

        prev_m = target['modalities'].get(modality, {})
        target['modalities'][modality] = {
            'confidence': round(max(float(prev_m.get('confidence', 0.0)), eff_conf), 3),
            'last_seen': ts,
            'reliable': bool(reliable),
        }
        return target['id']

    def evaluate(self, now_ts: Optional[float] = None) -> List[Dict[str, Any]]:
        ts = time.time() if now_ts is None else float(now_ts)
        active: List[Dict[str, Any]] = []
        kept: List[Dict[str, Any]] = []

        for h in self.hypotheses:
            age = ts - float(h['last_seen'])
            if age > self.stale_sec and not h['verified_sticky']:
                continue
            kept.append(h)

            miss_prob = 1.0
            contrib: List[str] = []
            for mod, info in h['modalities'].items():
                mod_age = max(0.0, ts - float(info['last_seen']))
                decay = (
                    math.exp(-mod_age / 30.0)
                    if not h['verified_sticky']
                    else max(0.5, math.exp(-mod_age / 60.0))
                )
                w = PRIMARY_WEIGHTS.get(mod, 0.2) * float(info['confidence']) * decay
                w = max(0.0, min(0.95, w))
                miss_prob *= (1.0 - w)
                contrib.append(mod)

            fused_conf = 1.0 - miss_prob
            # Supplementary CO2 tiny nudge only when elevated AND primary cues already exist
            if contrib and self.latest_co2_ppm >= 470.0:
                fused_conf = min(0.99, fused_conf + 0.03)
                if 'co2_context' not in contrib:
                    contrib.append('co2_context')

            primary_count = len([c for c in contrib if c != 'co2_context'])
            if (fused_conf >= 0.62 and (primary_count >= 2 or h['observations'] >= 2)) or h['verified_sticky']:
                classification = 'VERIFIED_SURVIVOR'
                h['verified_sticky'] = True
            else:
                classification = 'POSSIBLE_CANDIDATE'

            active.append({
                'id': h['id'],
                'x': h['x'],
                'y': h['y'],
                'fused_confidence': round(fused_conf, 3),
                'classification': classification,
                'observations': h['observations'],
                'contributing_sensors': contrib,
                'last_seen': h['last_seen'],
            })

        self.hypotheses = kept
        active.sort(key=lambda r: r['fused_confidence'], reverse=True)
        return active
