import copy
import unittest

from compare_models import compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.boxes = [dict(cls=1, xyxy=[0, 0, 10, 10])]
        self.snapshot = dict(classes=['SAFE', 'INJURED', 'HOSTAGE', 'THREAT'], images=[
            dict(path='frame.png', split='val', dataset_source='zed_left', boxes=self.boxes)])

    def review(self, cls):
        return [dict(path='frame.png', ground_truth=copy.deepcopy(self.boxes), evaluations={
            threshold: dict(predictions=[dict(cls=cls)],
                            matches=[[0, 0]] if cls == 1 else [],
                            unmatched_predictions=[] if cls == 1 else [0])
            for threshold in ('0.25', '0.5')})]

    def test_wrong_class_counts_as_miss_and_unmatched_prediction(self):
        result, images = compare(self.review(3), self.review(1), self.snapshot)
        scores = result['zed_left']['thresholds']['0.25']
        self.assertEqual(scores['baseline']['INJURED']['fn'], 1)
        self.assertEqual(scores['baseline']['THREAT']['fp'], 1)
        self.assertEqual(scores['v2']['INJURED']['tp'], 1)
        self.assertEqual(scores['v2']['ALL']['precision'], 1)
        self.assertEqual(images[0]['v2_correct'], 1)

    def test_different_images_rejected(self):
        with self.assertRaisesRegex(ValueError, 'same validation images'):
            compare([], self.review(1), self.snapshot)

    def test_different_ground_truth_rejected(self):
        changed = self.review(1)
        changed[0]['ground_truth'][0]['xyxy'][0] = 1
        with self.assertRaisesRegex(ValueError, 'Ground truth differs'):
            compare(self.review(1), changed, self.snapshot)


if __name__ == '__main__':
    unittest.main()
