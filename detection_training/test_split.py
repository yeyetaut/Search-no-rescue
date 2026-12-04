import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from prepare import default_split, parse_rule, prepare
from split import make_blocks, search, tally


def record(path, split='train', classes=(0,)):
    group = path.rsplit('_', 1)[0] if '/stop_' in path else path.rsplit('.', 1)[0]
    return dict(path=path, group=group, width=20, height=10, split=split, reviewed=True,
                boxes=[dict(cls=c, xyxy=[0, 0, 5, 5]) for c in classes])


class AssignRuleTests(unittest.TestCase):
    def test_later_rules_win_and_ranges_are_inclusive(self):
        rules = [parse_rule(r) for r in ('session4=train', 'session4/stop_040-052=val', 'session4/stop_053=exclude')]
        self.assertEqual(default_split('session4/stop_039_2.jpg', rules), 'train')
        self.assertEqual(default_split('session4/stop_040_2.jpg', rules), 'val')
        self.assertEqual(default_split('session4/stop_052_2.jpg', rules), 'val')
        self.assertEqual(default_split('session4/stop_053_2.jpg', rules), 'exclude')
        self.assertEqual(default_split('session1/stop_040_2.jpg', rules), 'train')

    def test_bad_rules_are_rejected(self):
        for bad in ('session4=training', 'session4/stop_x=val', 'session4'):
            with self.assertRaises(ValueError):
                parse_rule(bad)


class AppendTests(unittest.TestCase):
    def test_append_adds_only_new_groups_and_keeps_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            photos, annotations = Path(tmp) / 'photos', Path(tmp) / 'annotations.json'
            (photos / 'session1').mkdir(parents=True)
            Image.new('RGB', (20, 10)).save(photos / 'session1' / 'stop_001_0.jpg')
            with contextlib.redirect_stdout(io.StringIO()):
                prepare(photos, annotations)
            data = json.loads(annotations.read_text())
            data['images'][0].update(reviewed=True, boxes=[dict(cls=1, xyxy=[0, 0, 5, 5])])
            annotations.write_text(json.dumps(data))
            (photos / 'zed').mkdir()
            Image.new('RGB', (20, 10)).save(photos / 'zed' / 'run01_12-00-00.jpg')
            (photos / 'session1' / 'empty.jpg').write_bytes(b'')  # unreadable: skipped, not fatal
            with contextlib.redirect_stdout(io.StringIO()):
                prepare(photos, annotations, [parse_rule('zed=train')], append=True)
            images = json.loads(annotations.read_text())['images']
            self.assertEqual([r['path'] for r in images], ['session1/stop_001_0.jpg', 'zed/run01_12-00-00.jpg'])
            self.assertTrue(images[0]['reviewed'])
            self.assertEqual(images[0]['boxes'][0]['cls'], 1)
            self.assertEqual(images[1]['split'], 'train')
            self.assertEqual(len(list(Path(tmp).glob('annotations.backup-*.json'))), 1)


class SplitTests(unittest.TestCase):
    def test_blocks_keep_stops_and_runs_together(self):
        images = [record(f'session1/stop_00{i}_2.jpg') for i in range(1, 7)]
        images += [record('zed/run01_12-00-00.jpg'), record('zed/run01_12-00-10.jpg'),
                   record('zed/run02_12-05-00.jpg'), record('sample/stop_001_2.jpg'),
                   record('session2/stop_001_2.jpg', split='exclude')]
        blocks = make_blocks(images, 3, keep={'sample': 'test'})
        self.assertEqual(sorted(map(sorted, blocks)), [[0, 1, 2], [3, 4, 5], [6, 7], [8]])
        only_zed = make_blocks(images, 3, keep={}, only={'zed'})
        self.assertEqual(sorted(map(sorted, only_zed)), [[6, 7], [8]])

    def test_search_puts_every_class_in_every_split(self):
        images = [record(f'session1/stop_{i:03d}_2.jpg', classes=(i % 4,)) for i in range(1, 61)]
        blocks = make_blocks(images, 3, keep={})
        _, parts, totals = search(images, blocks, {}, {'val': 0.15, 'test': 0.15}, 20, 0)
        self.assertEqual(sum(parts[s]['images'] for s in parts), totals['images'])
        for split in ('train', 'val', 'test'):
            for cls in ('SAFE', 'INJURED', 'HOSTAGE', 'THREAT'):
                self.assertGreater(parts[split][cls], 0, (split, cls))
        self.assertEqual(tally(images, [0])['images'], 1)


if __name__ == '__main__':
    unittest.main()
