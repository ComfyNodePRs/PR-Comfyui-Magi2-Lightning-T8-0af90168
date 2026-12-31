"""Independent safetensors fixtures only. No real checkpoint is required."""
import json,unittest,tempfile,os
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from backend import stream, weights, t8_hybrid as mix, t8_fitq as fitq, t8_fitq_codec as codec
from backend.t8_resume import checkpoint_path

def banks(root):
    return tuple(str(root/f'moe_layer_{i:02}.safetensors')for i in range(2,38))

def metadata(**kwargs):
    return torch.tensor(list(json.dumps(kwargs).encode('utf8')),dtype=torch.uint8)

class TestMixedSources(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.base=self.root/mix.PRIMARY
        self.alt=self.root/'other'
        self.base.mkdir()
        self.alt.mkdir()
        self.paths=banks(self.alt)
        self.opt=weights.Swap(expert_banks=self.paths)

    def test_precision_options(self):
        self.assertEqual(mix.parse_layers(""),())
        self.assertEqual(mix.parse_layers("2-4， 02, 16, 36 - 37"),(2,3,4,16,36,37))
        self.assertEqual(mix.parse_layers("2-37"),tuple(range(2,38)))
        for bad in ("2,,3","37-2","1-3","2-38","2-3-4","2,","3.0","5 + 7","-4",None,"5"*600):
            with self.assertRaises(ValueError):mix.parse_layers(bad)
        for bad in ((1,),("3",),(3,2),(2,2),[2],(2.5,),(38,),None):
            with self.assertRaises(ValueError):replace(self.opt,int4_layers=bad)
        for n in (True,-1,26,.25,"2"):
            with self.assertRaises(ValueError):replace(self.opt,int4_opening=n)
        with self.assertRaises(ValueError):weights.Swap(int4_opening=1)
        with self.assertRaises(ValueError):weights.Swap(int4_layers=(2,))
        self.assertEqual(replace(self.opt,int4_layers=(2,4),int4_opening=25).int4_opening,25)
        from backend.memory import plan_clip
        planned=plan_clip(replace(self.opt,int4_layers=(2,4),int4_opening=5),1110,"cpu")
        self.assertEqual((planned.expert_banks,planned.int4_layers,planned.int4_opening),(self.paths,(2,4),5))

    def test_full_opening_and_static_hybrid_cache(self):
        transformer=object.__new__(stream.StreamingTransformer)
        transformer._staging=NS(prepared=None,unmapped_layers=0)
        transformer.cache=weights.HostCache(0)
        transformer.int4_history=[]
        transformer.options=replace(self.opt,int4_layers=(2,16,37),int4_opening=1)
        transformer.interrupt=transformer.on_layer=lambda:None
        transformer.cfg=None
        transformer.expert_banks=tuple(map(Path,self.paths))
        transformer.fitq=False
        main=[self.base/f'part{i}.safetensors' for i in range(41)]
        transformer.files=main
        for i,f in enumerate(main):save_file({'marker':torch.tensor(i)},f)
        for i,p in enumerate(self.paths,2):
            if i not in transformer.options.int4_layers:
                save_file({'marker':torch.tensor(-i)},p)
        calls=[]
        def load(f,layer,prefix,device,cache,source,fitq):
            i=len(calls)%40
            self.assertEqual(prefix,f'block.layers.{i}.')
            self.assertEqual(source,main[1+i])
            if i not in mix.INDICES:
                self.assertIsNone(fitq.bank)
                calls.append('core')
            elif transformer.int4_opening or i in transformer.options.int4_layers:
                self.assertIsInstance(fitq,mix.NativeLayer)
                self.assertIsNone(fitq.bank)
                self.assertEqual(fitq.temporary,i not in transformer.options.int4_layers)
                calls.append('native')
            else:
                self.assertEqual(int(fitq.bank.get_tensor('marker')),-i)
                calls.append('fitq')
            stub=NS(fmt='fitq2' if calls[-1]=='fitq' else 'convrot_w4a4')
            layer.mlp=NS(moe_mlp=NS(source_W_gate_up=stub,source_W_down=stub))
        with patch.object(stream.m,'TransformerLayer',lambda cfg,i:NS()),patch.object(stream,'_load',load),patch.object(stream,'_execute_layer'):
            for prefix in (True,False,False):
                transformer.int4_opening=prefix
                transformer._run_layers(torch.zeros(1),None,None)
                self.assertEqual(calls[-40:].count('native'),36 if prefix else 3)
                self.assertEqual(calls[-40:].count('fitq'),0 if prefix else 33)
                self.assertEqual(transformer.cache.frozen,not prefix)
            self.assertEqual(transformer.int4_history,[list(range(2,38)),[2,16,37],[2,16,37]])

    def test_temporary_bank_does_not_use_converted_cache(self):
        p=self.base/'tiny.safetensors'
        key='block.layers.2.mlp.moe_mlp.W_down'
        t=torch.randint(-100,100,(8,32,128),dtype=torch.int8)
        save_file({key+'.weight':t,key+'.weight_scale':torch.ones(8,32,1),
              key+'.comfy_quant':metadata(format='convrot_w4a4',num_experts=8)},p)
        cache=weights.HostCache(0)
        cache.row_limit=1
        with safe_open(p,framework='pt')as f:
            for temp in (False,True):
                value=mix.NativeLayer(f,p,'cpu',False,temporary=temp).experts(key,(8,32,256),cache)
                self.assertTrue(torch.equal(value.parts[0],t))
                self.assertIs(value.row_owner,None if temp else cache)
                self.assertTrue(value.rotated)

    def test_layout_and_boundaries(self):
        self.assertEqual(mix.source(self.base,self.paths),tuple(map(Path,self.paths)))
        for bad in [self.paths[:-1],self.paths[::-1],self.paths[1:]+self.paths[:1],
                    (self.paths[0],)*36,(str(self.root/'moe_layer_02.safetensors'),*self.paths[1:])]:
            with self.assertRaises(ValueError):weights.Swap(expert_banks=bad)
        with self.assertRaises(ValueError):mix.source(self.alt,self.paths)
        for i in range(40):
            p=self.base/str(i)
            self.assertEqual(mix.pair(i,p,self.paths),(p,self.paths[i-2] if 2<=i<38 else None))

    def test_exclude_primary_expert_payloads_and_reserve_scales(self):
        key='block.layers.2.mlp.'
        layouts={key+s+t:(0,2**23)for s in ('moe_mlp.W_down','moe_mlp.W_gate_up','split_linear')
                 for t in ('.weight','.weight_scale','.comfy_quant')}
        layouts[key+'moe_mlp.router.weight']=(0,2**22)
        inventory=list(mix.tensor_inventory(layouts))
        self.assertEqual(len(inventory),3)
        self.assertFalse(any('.moe_mlp.W_' in k for _,k,n in inventory))
        permanent=list(mix.tensor_inventory(layouts,native=True))
        self.assertEqual(set(permanent)-set(inventory),{
            (1,key+'moe_mlp.W_'+w+'.weight_scale',2**23) for w in ("down","gate_up")})
        self.assertEqual(mix.allocate(permanent,0)[1]-mix.allocate(inventory,0)[1],2*2**23)
        sizes=list(mix.scale_inventory(mix.INDICES))
        self.assertEqual(len(sizes),36*16*2)
        self.assertEqual(sum(s for _,k,s in sizes),36*16*256*(4096+512)*4)
        keys,reserve=mix.allocate(inventory+sizes,12*2**20)
        self.assertEqual(keys,{key+'split_linear.weight_scale',key+'moe_mlp.router.weight'})
        self.assertEqual(reserve,sum(s for _,k,s in sizes)+2**23)
        keys,amount=mix.allocate(sizes,0)
        self.assertEqual(keys,set())
        self.assertEqual(amount,sum(s for _,k,s in sizes))
        c=NS(remaining=3*1024**3)
        with patch.dict(os.environ,{'MAGI2_T8_HOT_ROWS':'1','MAGI2_T8_GATHER':'1','MAGI2_T8_PACK_DIR':''}):
            fitq.plan_rows(c,amount,replace(self.opt,ram_policy='rotating_rows'))
        self.assertEqual(c.fitq_row_bytes,(c.remaining-amount)//40)

    def test_mixed_row_rotation_isolated_by_storage_geometry(self):
        from backend import t8_hot_rows as ram
        budget=32*1024**2
        cache=NS(row_limit=2,fitq_row_bytes=96,row_pool={},row_layers={},rotate_rows=True,
                 remaining=budget,ram_used=0,frozen=False)
        st=self.root.stat()
        runs=lambda counts:[(0,0,4,counts,0,sum(counts))]
        first=runs([4,3,2,1])
        second=runs([0,1,3,4])
        def native(path,schedule):
            def bank(width):
                return NS(row_owner=cache,_source_stat=st,_file_parts=[(path,128,width,False)],shape=(4096,))
            return ram.attach(bank(ram.GATE),bank(ram.DOWN),schedule,lambda:budget,
                              priority=ram.frequencies(schedule))
        def other(path,schedule):
            def bank(width):
                return NS(row_owner=cache,_source_stat=st,
                          _file_parts=[s for i in range(16)for s in ((path,128+i*256*width,width,False),None)])
            return fitq.attach_rows(bank(32),bank(16),schedule,NS(last_scan=False))
        a=native("native",first)
        with patch.object(fitq,'_host_headroom',return_value=0):
            self.assertIsNone(other("fitq",first))
        with patch.object(fitq,'_host_headroom',return_value=budget):
            b=other("fitq",first)
        c=native("next",first)
        self.assertIs(a.rotation.pool,c.rotation.pool)
        self.assertIsNot(a.rotation.pool,b.rotation.pool)
        self.assertEqual(set(cache.row_pool),{(ram.GATE,ram.DOWN),(32,16)})
        charged=sum(v.extra_bytes for v in cache.row_pool.values())+sum(v.size for v in (a,b,c))
        self.assertEqual((cache.ram_used,cache.remaining),(charged,budget-charged))
        cache.frozen=True
        self.assertIs(a,native("native",second))
        self.assertIs(b,other("fitq",second))
        self.assertEqual(set(a.table),{0,1,2,3})
        self.assertEqual(set(b.table),{0,1,2,3})
        self.assertFalse(a.rotation.finish(a,cancel=True))
        for saved in b.saved.values():saved.update((2,3))
        self.assertEqual(b.rotation.finish(b),2)
        self.assertEqual([set(v.table) for v in (a,b,c)],[{0,1},{2,3},{0,1}])
        self.assertEqual([len(pool.free) for pool in cache.row_pool.values()],[2,2])
        self.assertEqual((cache.ram_used,cache.remaining),(charged,budget-charged))

    def test_multifile_selection_and_ordinary_path(self):
        transformer=object.__new__(stream.StreamingTransformer)
        transformer._staging=transformer.cache=None
        transformer.options=self.opt
        transformer.interrupt=transformer.on_layer=lambda:None
        transformer.cfg=None
        transformer.expert_banks=tuple(map(Path,self.paths))
        transformer.fitq=False
        main=[self.base/f'part{i}.safetensors' for i in range(41)]
        transformer.files=main
        for i,f in enumerate(main):
            save_file({'marker':torch.tensor(i)},f)
        for i,p in enumerate(self.paths,2):
            save_file({'marker':torch.tensor(-i)},p)
        seen=[]
        def load(f,layer,prefix,device,cache,source,fitq):
            i=len(seen)
            self.assertEqual(prefix,f'block.layers.{i}.')
            self.assertEqual(source,main[1+i])
            self.assertEqual(int(f.get_tensor('marker')),1+i)
            self.assertIsInstance(fitq,mix.Layer)
            if i in mix.INDICES:self.assertEqual(int(fitq.bank.get_tensor('marker')),-i)
            else:self.assertIsNone(fitq.bank)
            seen.append(i)
        with patch.object(stream.m,'TransformerLayer',lambda cfg,i:NS()),patch.object(stream,'_load',load),\
                patch.object(stream,'_execute_layer') as run:
            transformer._run_layers(torch.zeros(1),None,None)
            self.assertEqual(seen,list(range(40)))
            self.assertEqual(run.call_count,40)
            transformer.fitq=True
            transformer.expert_banks=()
            transformer.files=[main[0]]+[Path(self.paths[i-2]) if i in mix.INDICES else main[0] for i in range(40)]
            with patch.object(stream,'_load') as plain:
                transformer._run_layers(torch.zeros(1),None,None)
                self.assertEqual(plain.call_count,40)
                self.assertTrue(all(type(r.kwargs['fitq']) is fitq.Layer for r in plain.call_args_list))

    def test_actual_tensor_sources(self):
        p=self.base/'core-layer.safetensors'
        q=Path(self.paths[0])
        key='block.layers.2.mlp.'
        linear=key+'split_linear.'
        save_file({linear+'weight':torch.zeros(16,256,dtype=torch.int8),
                   linear+'weight_scale':torch.ones(16),linear+'comfy_quant':metadata(format='convrot_w4a4')},p)
        tensors={}
        for h in range(16):
            k=key+f'heads.{h}.w13.'
            tensors[k+'comfy_quant']=metadata(format='fitq2',version='2.0',code='fq2',kind='mhl_moe_bank',
                      unit=.03125,rot_in=512,rot_out=1,num_experts=256,in_features=512,out_features=16)
            tensors[k+'sign_in']=torch.full((16,),h,dtype=torch.int32)
            tensors[k+'streams']=torch.zeros((256,1,32*codec.CODES['fq2'].words),dtype=torch.int32)
            tensors[k+'s_row']=torch.full((256,16),float(h+1))
        save_file(tensors,q)
        with safe_open(p,framework='pt') as f,safe_open(q,framework='pt') as g:
            provider=mix.Layer(f,p,'cpu',g,q,False)
            m=provider.matrix(f,linear+'weight',(16,512),None)
            self.assertIsInstance(m,weights.Matrix)
            self.assertTrue(m.rotated)
            self.assertEqual(m.fmt,'convrot_w4a4')
            e=provider.experts(key+'moe_mlp.W_gate_up',(4096,16,512),None)
            self.assertIsInstance(e,fitq.HeadBank)
            for h in range(16):
                self.assertEqual(int(e.signs[h,0]),h)
                self.assertEqual(e.parts[h*2+1][7,0].item(),h+1)
            with self.assertRaises(ValueError):mix.Layer(f,p,'cpu').experts(key+'moe_mlp.W_down',(4096,16,512),None)

    def test_resume_identity_includes_bank_revision(self):
        marker=self.base/'model.safetensors.index.json'
        marker.touch()
        for path in self.paths:Path(path).touch()
        refs=NS(audio_parents=(),audios=(),images=(),videos=())
        with patch.dict(os.environ,{'MAGI2_T8_RESUME_DIR':str(self.root/'save')}):
            a=checkpoint_path(self.base,self.paths,torch.ones(1),None,refs,(7,3))
            Path(self.paths[-1]).write_bytes(b'changed')
            b=checkpoint_path(self.base,self.paths,torch.ones(1),None,refs,(7,3))
            self.assertNotEqual(a,b)

if __name__=='__main__':unittest.main()
