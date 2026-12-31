import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend import t8_dma


class GroupedTransfers(unittest.TestCase):
    def setUp(self):
        self.cpu = Mock(dtype='uint8', device=SimpleNamespace(type='cpu'))
        self.cpu.is_pinned.return_value = self.cpu.is_contiguous.return_value = True
        self.cpu.element_size.return_value = 1
        self.cpu.numel.return_value = 120
        self.cpu.data_ptr.return_value = 0x100000600
        self.gpu = Mock(dtype='uint8', device='cuda:1', is_cuda=True)
        self.gpu.is_contiguous.return_value = True
        self.gpu.numel.return_value = 104
        self.gpu.data_ptr.return_value = 0x200000500
        self.stream = SimpleNamespace(cuda_stream=41, device='cuda:1')
        self.spans = [(16, 35), (80, 82), (82, 120)]

    def copy(self):
        return t8_dma.batch(self.gpu, self.cpu, self.spans, 16, self.stream)

    @patch.object(t8_dma, '_entry')
    def test_rebase_full_pointer_width_and_order(self, entry):
        def driver(d, s, sizes, n, attrs, indexes, count, failure, stream):
            self.assertEqual((n, count, stream), (3, 1, 41))
            self.assertEqual(list(d), [0x200000500, 0x200000540, 0x200000542])
            self.assertEqual(list(s), [0x100000610, 0x100000650, 0x100000652])
            self.assertEqual(list(sizes), [19, 2, 38])
            self.assertEqual(ctypes.cast(attrs, ctypes.POINTER(t8_dma._Attributes))[0].srcAccessOrder, 1)
            self.assertEqual(ctypes.cast(indexes, ctypes.POINTER(ctypes.c_size_t))[0], 0)
            return 0
        entry.return_value = driver
        self.assertTrue(self.copy())

    @patch.object(t8_dma, '_entry')
    def test_no_unsafe_spans(self, entry):
        for spans in ([(1, 16)], [(16, 16)], [(30, 53), (52, 64)], [(16, 130)], [(30, 35), (20, 30)]):
            self.spans = spans
            with self.assertRaises(ValueError):
                self.copy()
        self.spans = [(16, 50)]
        self.cpu.numel.return_value = 119
        with self.assertRaises(ValueError):
            self.copy()
        entry.return_value.assert_not_called()

    @patch.object(t8_dma, '_entry')
    def test_fallback_and_driver_failure(self, entry):
        self.cpu.is_pinned.return_value = False
        self.assertFalse(self.copy())
        self.cpu.is_pinned.return_value = True
        self.stream.device = 'cuda:0'
        self.assertFalse(self.copy())
        self.stream.device = 'cuda:1'
        self.stream.cuda_stream = 0
        self.assertFalse(self.copy())
        entry.assert_not_called()
        self.stream.cuda_stream = 21
        entry.return_value = None
        self.assertFalse(self.copy())
        entry.return_value = Mock(side_effect=[1, 801, 700])
        self.assertFalse(self.copy())
        self.assertFalse(self.copy())
        with self.assertRaisesRegex(RuntimeError, '700'):
            self.copy()
