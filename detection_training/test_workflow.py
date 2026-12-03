import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from prepare import prepare
from review_predictions import evaluate


class WorkflowTests(unittest.TestCase):
    def test_prepare_groups_bursts_and_preserves_annotations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for session in ('session1', 'session3', 'new_session'):
                folder = root / 'photos' / session
                folder.mkdir(parents=True)
                for frame in range(1, 4):
                    Image.new('RGB', (20, 10)).save(folder / f'stop_001_{frame}.jpg')
            annotations = root / 'annotations.json'
            with contextlib.redirect_stdout(io.StringIO()):
                prepare(root / 'photos', annotations)
            data = json.loads(annotations.read_text())
            self.assertEqual(len(data['images']), 3)
            by_session = {r['path'].split('/')[0]: r for r in data['images']}
            self.assertEqual(by_session['session1']['split'], 'train')
            self.assertEqual(by_session['session3']['split'], 'val')
            self.assertEqual(by_session['new_session']['split'], 'exclude')
            self.assertTrue(all(r['path'].endswith('_2.jpg') and not r['reviewed'] and not r['boxes'] for r in data['images']))
            annotations.write_text('existing edits')
            with contextlib.redirect_stdout(io.StringIO()):
                prepare(root / 'photos', annotations)
            self.assertEqual(annotations.read_text(), 'existing edits')

    def test_empty_source_does_not_create_annotations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'No JPG/PNG'):
                prepare(root, root / 'annotations.json')
            self.assertFalse((root / 'annotations.json').exists())

    def test_matching_class_confidence_and_duplicates(self):
        gt = [dict(cls=0, xyxy=[0, 0, 10, 10])]
        def prediction(cls=0, confidence=0.9):
            return dict(cls=cls, confidence=confidence, xyxy=[0, 0, 10, 10])
        wrong = evaluate(gt, [prediction(cls=1)], 0.25)
        self.assertEqual(len(wrong['matches']), 0)
        self.assertEqual(len(wrong['missed']), 1)
        self.assertEqual(len(wrong['unmatched_predictions']), 1)
        duplicate = evaluate(gt, [prediction(), prediction(confidence=0.8)], 0.25)
        self.assertEqual(len(duplicate['matches']), 1)
        self.assertEqual(len(duplicate['unmatched_predictions']), 1)
        self.assertEqual(evaluate(gt, [prediction(confidence=0.1)], 0.25)['predictions'], [])


if __name__ == '__main__':
    unittest.main()
