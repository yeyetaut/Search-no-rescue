import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from dataset import build, validate_box, CLASSES


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.source=self.root/'source'
        self.source.mkdir()
        self.rows=[]
        for i,split in enumerate(('train','val')):
            Image.new('RGB',(100,80),(i*90,30,60)).save(self.source/f'{i}.jpg')
            self.rows.append(dict(path=f'{i}.jpg',group=str(i),width=100,height=80,
                split=split,reviewed=True,boxes=[dict(cls=c,xyxy=[10,10,30,30]) for c in range(4)]))

    def export(self):
        path=self.root/'annotations.json'
        path.write_text(json.dumps(dict(classes=CLASSES,images=self.rows)))
        with contextlib.redirect_stdout(io.StringIO()):
            return build(self.source,path,self.root/'out')

    def test_coordinate_conversion(self):
        self.assertEqual(validate_box(dict(cls=2,xyxy=[10,20,30,60]),100,80),
                         '2 0.20000000 0.50000000 0.20000000 0.50000000')

    def test_invalid_boxes(self):
        for xyxy in ([0,0,0,1],[-1,0,10,10],[0,0,101,10],[0,0,float('nan'),10]):
            with self.assertRaises(ValueError):
                validate_box(dict(cls=0,xyxy=xyxy),100,80)

    def test_unreviewed_is_not_negative(self):
        self.rows[1].update(reviewed=False,boxes=[])
        with self.assertRaisesRegex(ValueError,'reviewed'):
            self.export()
        self.assertFalse((self.root/'out').exists())

    def test_reviewed_negative_exports_empty_label(self):
        self.rows[1]['boxes']=[]
        self.export()
        self.assertEqual((self.root/'out/labels/val/1.txt').read_text(),'')

    def test_same_burst_cannot_cross_splits(self):
        self.rows[1]['group']='0'
        with self.assertRaisesRegex(ValueError,'crosses splits'):
            self.export()

    def test_exact_duplicate_cannot_cross_splits(self):
        (self.source/'1.jpg').write_bytes((self.source/'0.jpg').read_bytes())
        with self.assertRaisesRegex(ValueError,'crosses splits'):
            self.export()

    def test_missing_training_class_rejected(self):
        self.rows[0]['boxes'].pop()
        with self.assertRaisesRegex(ValueError,'THREAT'):
            self.export()

    def test_valid_export_no_test_split_invented(self):
        config=self.export()
        self.assertTrue((config.parent/'images/train/0.jpg').exists())
        self.assertNotIn('test:',config.read_text())
        self.assertEqual(json.loads((config.parent/'build_report.json').read_text())['train']['SAFE'],1)


if __name__=='__main__':
    unittest.main()
