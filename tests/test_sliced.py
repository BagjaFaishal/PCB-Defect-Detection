"""Unit tests for tile placement, coordinate mapping, NMS and mock inference."""

import unittest
from PIL import Image

from utils.sliced import (
    Candidate, Tile, global_nms, inspect_sliced, plan_tiles, translate_box, tile_grid_preview,
)


class Tensor:
    def __init__(self, data):
        self.data = data
    def cpu(self):
        return self
    def tolist(self):
        return self.data


class Boxes:
    def __init__(self, boxes, scores, classes):
        self.xyxy = Tensor(boxes)
        self.conf = Tensor(scores)
        self.cls = Tensor(classes)
    def __len__(self):
        return len(self.xyxy.data)


class Result:
    names = {0: "mouse_bite", 1: "missing_copper"}
    speed = {"inference": 5.0}
    def __init__(self, boxes, scores, classes):
        self.boxes = Boxes(boxes, scores, classes)


class MockTileModel:
    def __init__(self):
        self.calls = []
    def predict(self, source, **kwargs):
        self.calls.append(source.size)
        # 450x300 image, 300px tile, x offsets 0 and 150.
        # The same global defect at x=170..210 is returned by both tiles.
        if len(self.calls) == 1:
            return [Result([[170,50,210,90]], [.95], [0])]
        return [Result([[20,50,60,90],[100,100,130,140]], [.85,.75], [0,1])]


class EmptyModel:
    def predict(self, **kwargs):
        return [Result([], [], [])]


class SlicedTests(unittest.TestCase):
    def test_edge_coverage(self):
        for width,height in [(300,300),(450,300),(683,419),(120,400),(900,900)]:
            tiles=plan_tiles(width,height,300,.25)
            self.assertEqual(max(t.x1 for t in tiles),width)
            self.assertEqual(max(t.y1 for t in tiles),height)
            # Every pixel is covered by at least one tile.
            import numpy as np
            covered=np.zeros((height,width),dtype=bool)
            for t in tiles:
                self.assertGreater(t.x1,t.x0)
                self.assertGreater(t.y1,t.y0)
                self.assertLessEqual(t.x1-t.x0,300)
                self.assertLessEqual(t.y1-t.y0,300)
                covered[t.y0:t.y1,t.x0:t.x1]=True
            self.assertTrue(covered.all())

    def test_offset_clip(self):
        t=Tile(150,20,450,320)
        self.assertEqual(translate_box([-1,10,350,50],t),(150,30,450,70))
        self.assertIsNone(translate_box([1,10,0,20],t))

    def test_global_nms_is_class_aware(self):
        a=Candidate(0,"mouse_bite",.95,(10,10,50,50),1)
        b=Candidate(0,"mouse_bite",.80,(11,10,51,50),2)
        c=Candidate(1,"missing_copper",.75,(11,10,51,50),2)
        d=Candidate(0,"mouse_bite",.70,(80,80,90,90),2)
        self.assertEqual(global_nms([a,b,c,d],.5),[a,c,d])

    def test_end_to_end_overlap(self):
        model=MockTileModel()
        progress=[]
        image=Image.new("RGB",(450,300))
        result=inspect_sliced(model,image,.25,.7,"cpu",300,.25,.5,
                             progress=lambda i,n: progress.append((i,n)))
        self.assertEqual(model.calls,[(300,300),(300,300)])
        self.assertEqual(len(result.tiles),2)
        self.assertEqual(result.raw_count,3)
        self.assertEqual(result.suppressed_count,1)
        self.assertEqual(len(result.inspection.detections),2)
        first=result.inspection.detections.iloc[0]
        self.assertEqual((first["X1"],first["Y1"]), (170,50))
        self.assertEqual(progress[-1],(2,2))
        self.assertEqual(result.inspection.inference_ms,10.0)
        self.assertEqual(result.inspection.annotated.size,image.size)
        self.assertEqual(tile_grid_preview(image,result.tiles).size,image.size)

    def test_empty_and_limit(self):
        result=inspect_sliced(EmptyModel(),Image.new("RGB",(250,200)),.25,.7,"cpu")
        self.assertEqual(len(result.tiles),1)
        self.assertTrue(result.inspection.detections.empty)
        with self.assertRaises(ValueError):
            plan_tiles(5000,5000,256,.5)


if __name__=="__main__":
    unittest.main()
