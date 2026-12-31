import ctypes
import sys
import unittest
from unittest.mock import patch, Mock

from backend import t8_win_memory as mem, weights

GB = 1024**3

class CommitLimitTests(unittest.TestCase):
    def test_available_commit(self):
        self.assertEqual(mem.cache_bound(10*GB,None),10*GB)
        self.assertEqual(mem.cache_bound(10*GB,(50*GB,51*GB)),10*GB)
        self.assertEqual(mem.cache_bound(20*GB,(150*GB,21*GB)),14*GB)
        self.assertEqual(mem.cache_bound(20*GB,(160*GB,4*GB)),0)
        self.assertEqual(mem.cache_bound(17*GB,(20*GB,13*GB)),13*GB)
        self.assertEqual(mem.cache_bound(12*GB,(160*GB,90*GB)),12*GB)
        self.assertEqual(mem.cache_bound(32*GB,(1024*GB,25*GB)),17*GB)

    def test_snapshot(self):
        self.assertEqual(ctypes.sizeof(mem._Status),64)
        def fill(address):
            item = ctypes.cast(address,ctypes.POINTER(mem._Status)).contents
            self.assertEqual(item.dwLength,64)
            item.ullTotalPageFile = 150*GB
            item.ullAvailPageFile = 23*GB
            return 1
        with patch.object(mem.sys,"platform","win32"), patch.object(mem,"_reader",return_value=fill):
            self.assertEqual(mem.snapshot(),(150*GB,23*GB))
        with patch.object(mem.sys,"platform","win32"):
            for error in (OSError,AttributeError):
                with patch.object(mem,"_reader",side_effect=error):
                    self.assertIsNone(mem.snapshot())
            with patch.object(mem,"_reader",return_value=lambda p:0):
                self.assertIsNone(mem.snapshot())

    def test_readahead_not_charged_as_anonymous_allocation(self):
        import psutil
        with patch.object(psutil,"virtual_memory",return_value=Mock(available=24*GB)), \
             patch.object(weights,"_container_available",return_value=None), \
             patch.object(mem.sys,"platform","win32"), \
             patch.object(mem,"snapshot",return_value=(160*GB,19*GB))as sample:
            self.assertEqual(weights._readahead_capacity(),24*GB)
            sample.assert_not_called()
            self.assertEqual(weights._host_headroom(),3*GB)
            sample.assert_called_once_with()

    def test_native_query(self):
        result=mem.snapshot()
        if sys.platform!="win32":
            self.assertIsNone(result)
        else:
            self.assertIsNotNone(result)
            total,left=result
            self.assertGreater(total,0)
            self.assertLessEqual(left,total)
