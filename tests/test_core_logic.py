import py_compile
import tempfile
import unittest
from pathlib import Path

from sparkx_rescue.semantic_memory import SemanticMemory
from sparkx_rescue.sensor_fusion_engine import SensorFusionEngine


class TestSparkXCoreLogic(unittest.TestCase):
    def test_survivor_verification_and_false_noise_gating(self) -> None:
        mem = SemanticMemory()
        sid, is_new = mem.record_survivor(3.5, -3.9, 0.72, 'opencv')
        self.assertTrue(is_new)
        self.assertEqual(mem.survivors[0]['verification'], 'candidate')
        # Single-observation OpenCV glitches must not hijack navigation yet
        self.assertIsNone(mem.get_next_unrescued_survivor())

        # Second consistent observation promotes candidate -> verified
        sid2, is_new2 = mem.record_survivor(3.55, -3.88, 0.91, 'opencv')
        self.assertEqual(sid, sid2)
        self.assertFalse(is_new2)
        self.assertEqual(mem.survivors[0]['verification'], 'verified')
        self.assertIsNotNone(mem.get_next_unrescued_survivor())

        # Transient 1-obs doorway candidate + 1-obs YOLO hallucination get pruned after 12s
        mem.record_survivor(0.8, 3.5, 0.74, 'opencv')
        mem.record_landmark('chair', 3.4, -2.8, 0.66, 'yolo')
        self.assertEqual(mem.to_dict()['summary']['total_survivors_detected'], 1)
        removed = mem.prune_stale_candidates(12.0, now_ts=mem.survivors[-1]['first_seen'] + 15.0)
        self.assertEqual(removed, 1)
        self.assertNotIn('chair', mem.landmarks)

    def test_clue_resolution_and_disk_restore(self) -> None:
        mem = SemanticMemory()
        mem.set_rescue_base(-4.2, -4.2)
        sid, _ = mem.record_survivor(3.5, -3.9, 0.90, 'yolo')
        hint = {'landmark': 'red_tank', 'relation': 'beside', 'text': 'Beside red tank'}
        mem.mark_survivor_rescued(sid, hint)
        self.assertIsNone(mem.get_actionable_clue())

        mem.record_landmark('red_tank', -4.1, 3.96, 0.92, 'opencv')
        match = mem.get_actionable_clue()
        self.assertIsNotNone(match)
        self.assertEqual(match[0]['landmark'], 'red_tank')

        with tempfile.TemporaryDirectory() as tmpdir:
            mem.save(tmpdir, 'semantic_memory.json')
            restored = SemanticMemory()
            self.assertTrue(restored.load(tmpdir, 'semantic_memory.json'))
            self.assertEqual(restored.to_dict()['summary']['total_survivors_rescued'], 1)
            self.assertIn('red_tank', restored.landmarks)
            self.assertEqual(restored._next_survivor_id, 2)
            restored.mark_clue_resolved('red_tank')
            self.assertEqual(restored.to_dict()['summary']['pending_clues_unresolved'], 0)

    def test_all_python_modules_compile(self) -> None:
        root = Path(__file__).resolve().parent.parent
        py_files = list((root / 'sparkx_rescue').glob('*.py')) + list((root / 'launch').glob('*.py'))
        self.assertGreater(len(py_files), 0)
        for path in py_files:
            py_compile.compile(str(path), doraise=True)

    def test_sensor_fusion_constraints_and_multimodal_promotion(self) -> None:
        eng = SensorFusionEngine()
        # High CO2 alone (plants/ventilation) must NEVER create or verify a survivor
        eng.update_co2(850.0)
        self.assertEqual(eng.evaluate(now_ts=100.0), [])

        # Moving seismic reading must be ignored (motor vibration masks ground signal)
        self.assertIsNone(eng.add_observation(3.6, -4.0, 'virtual_seismic', 0.9, now_ts=100.0, reliable=False))
        self.assertEqual(eng.evaluate(now_ts=100.0), [])

        # Single weak acoustic cue remains POSSIBLE_CANDIDATE
        eng.add_observation(3.6, -4.0, 'virtual_acoustic', 0.85, now_ts=101.0, reliable=True)
        res1 = eng.evaluate(now_ts=101.0)
        self.assertEqual(len(res1), 1)
        self.assertEqual(res1[0]['classification'], 'POSSIBLE_CANDIDATE')

        # Adding OpenCV + Thermal + Stationary Seismic fuses into VERIFIED_SURVIVOR
        eng.add_observation(3.55, -3.95, 'opencv', 0.92, now_ts=102.0, reliable=True)
        eng.add_observation(3.6, -4.0, 'virtual_thermal', 0.90, now_ts=102.0, reliable=True)
        eng.add_observation(3.6, -4.0, 'virtual_seismic', 0.88, now_ts=102.0, reliable=True)
        res2 = eng.evaluate(now_ts=102.0)
        self.assertEqual(res2[0]['classification'], 'VERIFIED_SURVIVOR')
        self.assertGreater(res2[0]['fused_confidence'], 0.62)
        self.assertIn('virtual_thermal', res2[0]['contributing_sensors'])


if __name__ == '__main__':
    unittest.main()
