import py_compile
import tempfile
import unittest
from pathlib import Path

from sparkx_rescue.semantic_memory import SemanticMemory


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


if __name__ == '__main__':
    unittest.main()
