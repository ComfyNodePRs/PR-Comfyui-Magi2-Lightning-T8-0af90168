"""Item-granular Wan and EAR caches must preserve placement and independence."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock,patch
from contextlib import ExitStack
import torch
import numpy as np

from backend import media,references as r,vae2_2,ear_vae
from backend.t8_media_cache import _content,ReferenceMemo
from backend.t8_vision_cache import VisualCache


class TestReferenceMemo(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.vae,self.ear,self.stats=(Path(tmp.name)/k for k in ('wan.pth','ear.pyt','stats.safetensors'))
        for path in (self.vae,self.ear,self.stats):
            path.write_bytes(path.name.encode())
        self.cache=VisualCache(1)
        self.image=r.ReferenceGroup('image',image=np.arange(16*16*3,dtype=np.uint8).reshape(16,16,3))
        self.image2=replace(self.image,image=self.image.image[:,::-1])
        self.audio=r.AudioTrack(torch.linspace(-.03,.07,88200)[None],44100)
        self.alt=replace(self.audio,waveform=self.audio.waveform+.01)
        self.solo=r.ReferenceGroup('audio',audio=self.audio)
        self.video=r.ReferenceGroup('video',video_frames=np.full((25,12,16,3),41,np.uint8),
                                    video_fps=12.5,audio=self.audio)
        self.video2=replace(self.video,video_frames=self.video.video_frames+33,audio=None)
        self.events=[]
        self.loads=[]
        self.progress=[]
        self.activate=Mock()
        stack=ExitStack()
        self.addCleanup(stack.close)
        def codec(kind):
            def load(path,device):
                self.loads.append(kind)
                def apply(x,**kw):
                    self.events.append(kind)
                    if kind=='ear':
                        return x.new_full((1,7,64),float(x.flatten()[0]))
                    return x.new_full((1,48,1,2,2),float(x.flatten()[0]))
                return apply
            return load
        for obj,name,fn in (
            (vae2_2,'load_encoder',codec('image')),
            (vae2_2,'load_video_encoder',codec('video')),
            (ear_vae,'load_encoder',codec('ear')),
            (ear_vae,'normalize_latents',lambda x,path:x*10.),
            (r,'prepare_reference_image',lambda x,**kw:np.ascontiguousarray(x)[None]),
            (r,'prepare_reference_video',lambda x,f:x[:5]),
            (r,'prepare_reference_audio',lambda t:t.waveform)):
            stack.enter_context(patch.object(obj,name,fn))

    def encode(self,*items,**kwargs):
        self.loads.clear()
        self.events.clear()
        self.progress.clear()
        self.activate.reset_mock()
        return media.encode_references(r.ReferenceBundle(items),self.vae,self.ear,'cpu',
            vision_cache=self.cache,prepare=self.activate,progress=lambda i,n:self.progress.append((i,n)),
            **kwargs)

    def test_reorder_update_and_clone(self):
        first=self.encode(self.image,self.image2)
        self.assertEqual(self.events,['image','image'])
        self.assertEqual(self.loads,['image'])
        expected=first.images[0].clone()
        with torch.inference_mode():
            first.images[0].zero_()
        swapped=self.encode(self.image2,self.image)
        self.assertEqual(self.loads,[])
        self.activate.assert_not_called()
        self.assertEqual(self.progress,[(0,2),(1,2),(2,2)])
        self.assertTrue(torch.equal(swapped.images[1],expected))
        self.assertTrue(torch.equal(swapped.images[0],first.images[1]))
        self.assertNotEqual(swapped.images[0].data_ptr(),first.images[1].data_ptr())
        changed=replace(self.image2,image=self.image2.image+1)
        self.encode(changed,self.image)
        self.assertEqual(self.events,['image'])
        self.assertEqual((self.cache.hits,self.cache.misses),(3,3))
        self.encode(changed,self.image,image_budget="1024")
        self.assertEqual(self.events,['image','image'])

    def test_shared_images_dont_alias(self):
        both=self.encode(self.image2,replace(self.image2,image=self.image2.image.copy()))
        self.assertEqual(self.events,['image'])
        self.assertNotEqual(both.images[0].data_ptr(),both.images[1].data_ptr())
        self.encode(self.image2,self.video2)
        self.assertEqual(self.events,['video','video'])  # distinct image codec
        self.encode(self.image2)
        self.assertFalse(self.events)

    def test_replace_sound_move_parent_and_mute(self):
        first=self.encode(self.video,self.video2,self.solo)
        self.assertEqual(first.audio_parents,[0,-1])
        self.assertEqual(self.events,['video','video','ear'])
        self.assertFalse(first.audio_normalized)
        self.activate.assert_called_once()
        swapped=self.encode(self.solo,self.video2,self.video)
        self.assertEqual(swapped.audio_parents,[-1,1])
        self.assertTrue(torch.equal(first.videos[1],swapped.videos[0]))
        self.assertFalse(self.loads)
        modified=self.encode(self.video2,replace(self.video,audio=self.alt))
        self.assertEqual(modified.audio_parents,[1])
        self.assertEqual(self.events,['ear'])
        self.assertEqual(self.loads,['ear'])
        self.assertFalse(torch.equal(first.audios[0],modified.audios[0]))
        self.assertTrue(torch.equal(first.videos[0],modified.videos[1]))
        muted=self.encode(replace(self.video,audio=None))
        self.assertEqual(muted.audio_parents,[])
        self.assertFalse(self.loads)

    def test_independent_codec_inputs(self):
        self.encode(self.image,self.video,self.solo)
        self.encode(self.image,self.video,self.solo,image_budget='1024')
        self.assertEqual(self.events,['video'])
        self.encode(self.image,replace(self.video,video_fps=12.),self.solo)
        self.assertEqual(self.events,['video'])
        self.ear.write_bytes(b'new codec')
        self.encode(self.image,self.video,self.solo)
        self.assertEqual(self.events,['ear'])
        self.vae.write_bytes(b'new Wan weights')
        self.encode(self.image,self.video,self.solo)
        self.assertEqual(self.events,['video','video'])
        self.encode(replace(self.solo,audio=replace(self.audio,sample_rate=44101)))
        self.assertEqual(self.events,['ear'])

    def test_normalization_and_identity(self):
        unnormalized=self.encode(self.solo)
        normalized=self.encode(self.solo,stats_path=self.stats)
        self.assertTrue(normalized.audio_normalized)
        self.assertTrue(torch.equal(unnormalized.audios[0]*10,normalized.audios[0]))
        self.assertEqual(self.events,['ear'])
        self.encode(self.solo,stats_path=self.stats)
        self.assertEqual(self.events,[])
        self.stats.write_bytes(b'new stats')
        self.encode(self.solo,stats_path=self.stats)
        self.assertEqual(self.events,['ear'])
        self.encode(self.solo)
        self.assertFalse(self.events)
        self.ear.unlink()
        with self.assertRaises(FileNotFoundError):self.encode(self.solo)

    def test_no_partial_publish(self):
        class Stop(Exception):pass
        with self.assertRaises(Stop):
            self.encode(self.image,self.image2,interrupt=Mock(side_effect=[None,Stop]))
        self.assertEqual(self.cache.used,0)
        with self.assertRaises(Stop):
            self.encode(self.image,interrupt=Mock(side_effect=[None,Stop]))
        self.assertEqual(self.cache.used,0)
        with patch.object(vae2_2,'load_encoder',return_value=lambda x:torch.full((1,48,1,1,1),float("nan"))):
            with self.assertRaisesRegex(ValueError,'nonfinite'):
                self.encode(self.image)
        self.assertEqual(self.cache.used,0)
        memo=ReferenceMemo(self.cache,'cpu')
        key=memo.key('audio',self.audio.waveform,44100,self.ear)
        memo.remember(key,torch.ones(3,64))
        self.ear.write_bytes(b'a changed codec')
        with self.assertRaises(RuntimeError):memo.publish()
        self.assertEqual(self.cache.used,0)

    def test_budget_device_determinism_and_empty_hit_interrupt(self):
        self.encode(self.image)
        with self.assertRaisesRegex(OSError,'cancel'):
            self.encode(self.image,interrupt=Mock(side_effect=OSError('cancel')))
        with patch.object(torch,'are_deterministic_algorithms_enabled',return_value=not torch.are_deterministic_algorithms_enabled()):
            self.encode(self.image)
            self.assertEqual(self.events,['image'])
        self.cache=VisualCache(0)
        self.encode(self.image,self.image)
        self.assertEqual(self.events,['image','image'])
        self.assertEqual((self.cache.used,self.cache.hits,self.cache.misses),(0,0,0))
        self.cache=VisualCache(1)
        self.cache.capacity=1
        self.encode(self.video)
        self.encode(self.video)
        self.assertEqual(self.events,['video','ear'])
        self.assertEqual(self.cache.used,0)
        self.cache=object()
        with self.assertRaises(TypeError):self.encode(self.solo)

    def test_logged_counts_include_sharing_within_bundle(self):
        with self.assertLogs('backend.t8_media_cache',level='INFO') as messages:
            self.encode(self.image,self.image,self.solo)
            self.encode(self.image,self.solo)
        self.assertIn('1 reused, 2 encoded',messages.output[0])
        self.assertIn('2 reused, 0 encoded',messages.output[1])

    def test_content_hash_shape_type_and_noncontinuous(self):
        image=self.image2.image
        self.assertEqual(_content(image),_content(image.copy()))
        self.assertNotEqual(_content(image),_content(image.astype('int8')))
        self.assertNotEqual(_content(image),_content(image.reshape(-1)))
        self.assertNotEqual(_content(self.image.image),_content(image))
        self.assertIsNone(_content(object()))
