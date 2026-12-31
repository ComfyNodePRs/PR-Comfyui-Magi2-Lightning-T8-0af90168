"""Contiguous row placement does not change active expert identity."""
import os, tempfile, random, unittest
from unittest.mock import patch

from backend import t8_row_blocks as b, t8_hot_rows as hot, t8_row_lane as lane


class TestBlocks(unittest.TestCase):
    def test_reference_coverage(self):
        rng=random.Random(7192)
        counts=[rng.choice((0,0,1,2,3,8,11,23))for _ in range(4096)]
        exclude=set(rng.sample(range(4096),310))
        data={i:n for i,n in enumerate(counts)if n and i not in exclude}
        jobs=[(i//256,i,i+256,counts[i:i+256],0,0)for i in range(0,len(counts),256)]
        for n in (0,3,307,4080):
            for width in b.WIDTHS:
                with patch.dict(os.environ,MAGI2_T8_ROW_BLOCK=str(width)):
                    got=hot.choose(jobs,n,exclude)
                    self.assertEqual(got,b.rank(data,n,width))
                    self.assertEqual(len(got),min(n,len(data)))
                    self.assertEqual(got,sorted(set(got)))
                    self.assertTrue(set(got)<=set(data))
                    self.assertEqual(hot.choose(jobs,n,exclude,priority=counts),b.rank(data,n,1))
        with patch.dict(os.environ,MAGI2_T8_ROW_BLOCK='bad'):
            self.assertEqual(hot.choose(jobs,9,exclude),b.rank(data,9,1))

    def test_missing_and_boundaries(self):
        scores={0:91,1:3,255:4,256:110,508:1,509:1,510:2,511:1}
        self.assertEqual(b.rank(scores,2,1),[0,256])
        self.assertEqual(b.rank(scores,4,4),[508,509,510,511])
        self.assertEqual(b.rank(scores,5,4),[0,508,509,510,511])
        for q in ((scores,0,3),({},-1,1),({4096:5},4,16),({1:0},4,8)):
            with self.assertRaises(ValueError):b.rank(*q)

    def test_secondary(self):
        with tempfile.TemporaryDirectory()as folder:
            counts=[100,0,0,60,2,1,1,1]+[0]*4088
            for i in range(4):lane.store_counts(folder,'t.bin',counts)
            self.assertEqual(lane.frequent(folder,'t.bin',2),[0,3])
            self.assertEqual(lane.frequent(folder,'t.bin',4,block=4),[4,5,6,7])
            self.assertEqual(lane.frequent(folder,'t.bin',12,block=8),[0,3,4,5,6,7])
            with self.assertRaises(ValueError):lane.frequent(folder,'t.bin',4,block=5)
