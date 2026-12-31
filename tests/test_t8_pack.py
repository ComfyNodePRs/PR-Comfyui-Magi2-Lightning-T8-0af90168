import unittest
import numpy as np
from backend import t8_entropy as codec, t8_pack as pack
from backend.t8_gather import runs


class PackedWindows(unittest.TestCase):
    def test_offsets_and_skipped_blocks(self):
        for lead in (0, 16, 1020):
            for counts in ([1,1,1,1,1,1], [1,0,0,1,0,1], [0,1,0,1,1,0]):
                tables = [lead + np.arange(37,dtype=np.int64)*12484, 500000+np.arange(25,dtype=np.int64)*12280]
                ix, spans, size = pack.windows(tables, [codec.RAW*3,codec.RAW*2], 2, 8, runs(counts), 2**20)
                pos = sum(x.nbytes for x in ix)
                for dst, length, off in spans:
                    self.assertEqual((dst|length|off)&4095,0)
                    self.assertGreaterEqual(dst,pos)
                    pos = dst+length
                self.assertEqual(size,pos)
                for j,ox in enumerate(ix):
                    n=3-j
                    for i,count in enumerate(counts):
                        for k in range(i*n,(i+1)*n):
                            if not count:
                                self.assertTrue(ox[k]<0 or ox[k+1]<0)
                                continue
                            dst,end=ox[k:k+2]
                            self.assertTrue(any(p<=dst<end<=p+w and tables[j][2*n+k]==off+dst-p
                                                for p,w,off in spans))

    def test_no_invalid_ranges(self):
        with self.assertRaises(ValueError):
            pack.windows([],[],8,7,None,100)
        with self.assertRaises(ValueError):
            pack.windows([np.array([0,8192])],[codec.RAW],0,1,None,128)
        with self.assertRaises(ValueError):
            pack.windows([np.array([0,8192])],[codec.RAW],0,2,None,16384)
