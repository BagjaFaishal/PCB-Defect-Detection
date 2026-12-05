from html.parser import HTMLParser
import unittest

import pandas as pd
from PIL import Image

from utils.detection import COLUMNS, Inspection
from utils.reporting import ReportEntry, ambiguous_pairs, build_report


def make_inspection():
    rows=[
        [1,"open",66.97,600.14,418.2,624.77,439.92],
        [2,"mouse_bite",49.03,600.58,418.63,625.74,438.71],
        [3,"open",90,600.14,418.2,624.77,439.92],
        [4,"stain",75,0,0,10,10],
    ]
    image=Image.new("RGB",(900,600))
    return Inspection(image,image.copy(),pd.DataFrame(rows,columns=COLUMNS),25,15)


class ReportingTests(unittest.TestCase):
    def test_cross_class_pairs(self):
        df=make_inspection().detections
        pairs=ambiguous_pairs(df)
        self.assertEqual(len(pairs),2)
        self.assertAlmostEqual(pairs.iloc[0]["IoU"],.876,places=2)
        self.assertEqual(len(df),4)   # no suppression or mutation

    def test_empty_pairs(self):
        self.assertTrue(ambiguous_pairs(pd.DataFrame(columns=COLUMNS)).empty)

    def test_offline_report_with_escaping(self):
        html=build_report("<Inspection>","Sliced",[
            ReportEntry("<sample>.jpg",make_inspection()),
            ReportEntry("broken.png",None,"<script>bad</script>")
        ],{"Model":"best.pt","Threshold":.25},notes=["Offline report"]).decode()
        self.assertIn("&lt;sample&gt;.jpg",html)
        self.assertNotIn("<script>",html)
        self.assertIn("data:image/jpeg;base64,",html)
        self.assertIn("Potensi ambiguitas",html)
        self.assertIn("Ctrl+P",html)
        parser=HTMLParser()
        parser.feed(html)


if __name__=="__main__":
    unittest.main()
