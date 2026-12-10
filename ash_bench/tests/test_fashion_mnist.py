import struct
import unittest
from unittest.mock import patch
import numpy as np
from ash_bench.tasks.fashion_mnist import (
    decode_idx, downsample_4bit, shift_image, invert_4bit, generate_t2_episode,
)

class FashionMnistTest(unittest.TestCase):
    def test_idx_rejects_truncation_and_bad_labels(self):
        valid=struct.pack('>IIII',2051,2,28,28)+bytes(2*784)
        self.assertEqual(decode_idx(valid,True).shape,(2,28,28))
        with self.assertRaises(ValueError):decode_idx(valid[:-1],True)
        with self.assertRaises(ValueError):decode_idx(struct.pack('>II',2049,1)+b'\x0a',False)

    def test_downsample_range_and_constant_images(self):
        images=np.stack([np.full((28,28),v,dtype=np.uint8) for v in [0,17,128,255]])
        output=downsample_4bit(images)
        self.assertEqual(output.shape,(4,16,16))
        for image,level in zip(output,[-8,-7,0,7]):self.assertTrue(np.all(image==level))

    def test_shift_does_not_wrap(self):
        image=np.full((16,16),-8,dtype=np.int8);image[15,15]=7
        self.assertTrue(np.all(shift_image(image,1,1)==-8))
        self.assertEqual(shift_image(image,-1,-2)[14,13],7)

    def test_four_bit_polarity_is_bijective(self):
        values=np.arange(-8,8,dtype=np.int8)
        np.testing.assert_array_equal(np.sort(invert_4bit(values)),values)
        np.testing.assert_array_equal(invert_4bit(invert_4bit(values)),values)

    def test_paired_episode_test_set_does_not_depend_on_train_count(self):
        rng=np.random.default_rng(6)
        data=(rng.integers(0,256,(50,28,28),dtype=np.uint8),np.arange(50,dtype=np.uint8)%10,
              rng.integers(0,256,(30,28,28),dtype=np.uint8),np.arange(30,dtype=np.uint8)%10)
        with patch('ash_bench.tasks.fashion_mnist.load_fashion_mnist',return_value=data):
            small=generate_t2_episode(42,n_train=12,n_test=15)
            large=generate_t2_episode(42,n_train=24,n_test=15)
            other=generate_t2_episode(43,n_train=12,n_test=15)
        np.testing.assert_array_equal(small.train_inputs,large.train_inputs[:12])
        np.testing.assert_array_equal(small.test_inputs,large.test_inputs)
        np.testing.assert_array_equal(small.test_targets,large.test_targets)
        self.assertFalse(np.array_equal(small.test_inputs,other.test_inputs))
        self.assertEqual(small.vocab_or_num_classes,10)
        self.assertGreaterEqual(small.train_inputs.min(),-8)
        self.assertLessEqual(small.train_inputs.max(),7)

if __name__=='__main__':unittest.main()
