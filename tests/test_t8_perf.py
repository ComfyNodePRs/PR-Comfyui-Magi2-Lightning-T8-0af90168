"""Bounded user-facing timing and rate reports."""
import unittest
from unittest.mock import patch
from backend.t8_perf import describe
from backend.weights import PinnedStaging

class PerformanceMessages(unittest.TestCase):
    def test_precision_report_distinguishes_empty_and_measured_passes(self):
        opts=dict(weight_format="convrot-int4+fitq-experts",int4_layers=[2,7],
                  int4_expert_layers_by_pass=[36,36,2,2],fitq_fused_calls=9)
        text=describe(opts)
        self.assertIn("36、36、2、2",text)
        self.assertIn("层号为 2、7",text)
        self.assertNotIn("主干搭配 36 层 FITQ",text)
        opts.update(int4_expert_layers_by_pass=[],fitq_fused_calls=0)
        self.assertIn("未执行新的专家计算",describe(opts))

    def test_name_both_sides_of_hybrid(self):
        hybrid=describe(dict(weight_format="convrot-int4+fitq-experts",expert_bank_count=36,
                             fitq_fused_calls=90,fitq_decode_calls=22))
        self.assertIn("INT4 主干搭配 36 层 FITQ 路由专家",hybrid)
        self.assertIn("融合投影 90 次，独立解码 22 次",hybrid)
        self.assertNotIn("INT4 主干",describe(dict(weight_format="magi2-fitq2-v1")))

    def test_aligned_counts_are_local(self):
        from backend.t8_int4 import profile_fusion, record_aligned
        stats = dict(int4_requested="aligned")
        with profile_fusion(stats):
            self.assertEqual(record_aligned(5),5)
            with profile_fusion(None):
                record_aligned(4)
            record_aligned(4,True)
        self.assertIn("顺序累加 2 个路由头，其中分段累加 1 个",describe(stats))
        self.assertIn("未使用 aligned",describe(dict(int4_requested="aligned")))

    def test_actual_kernel_trace_reports_fallback_without_inventing_usage(self):
        msg=describe(dict(attention_requested="sage_fine",sage_fine_fallbacks=1,qk_int8_calls=315,
                          dense_calls=5,int4_requested="dual8",dual8_fallbacks=9,dual8_calls=123))
        self.assertIn("选择 sage_fine",msg)
        self.assertNotIn("sage_fine 320 次",msg)
        self.assertIn("注意力发生回退",msg)
        self.assertIn("QK INT8 315 次",msg)
        self.assertIn("dense 5 次",msg)
        self.assertIn("dual8 专家投影实测 123 次，回退 9 次",msg)

    def test_actual_prefetch_and_protected_attention(self):
        msg=describe(dict(attention_requested='sol_fast',sol_calls=8,dense_calls=4,
                          sol_protected_calls=4,primed_batches=10,slab_h2d_partial=3,
                          slab_h2d_bytes=5*10**9,slab_h2d_omitted=13*10**9,
                          staged_reads=[dict(bytes=10**9,seconds=1.)]))
        self.assertIn('Sol 8 次',msg)
        self.assertIn('保护规则生效 4 次',msg)
        self.assertNotIn('注意力发生回退',msg)
        self.assertIn('提前预取 10 批',msg)
        self.assertIn('传输 5.00 GB，跳过 13.00 GB',msg)

    def test_replica_only_does_not_reset_primary_stall(self):
        st = PinnedStaging('windows_nvme')
        self.addCleanup(st.clear)
        mib = 2**20
        with self.assertLogs('backend.weights',level='INFO') as events:
            for _ in range(10):
                st.account_read(80*mib,1.1,16*mib,(1.,.003))
            st.account_read(32*mib,.008,32*mib,(0.,.008))
            st.account_read(32*mib,.012,31*mib,(.01,.009))
            self.assertEqual(st._slow_run,10)
            st.account_read(80*mib,.023,16*mib,(.02,.003))
        self.assertEqual(len(events.records),2)
        self.assertIn('主盘',events.output[-1])
        self.assertEqual(st._slow_run,0)
        self.assertEqual(st.stripe_bytes,(11*16+32+31)*mib)
        self.assertEqual(st.direct_bytes,(11*80+64)*mib)
        self.assertAlmostEqual(st.primary_seconds,10.03)
        self.assertAlmostEqual(st.stripe_seconds,.05)
        msg=describe({'staged_reads':[dict(bytes=3*10**9,seconds=1.,secondary_bytes=10**9)]})
        self.assertIn('主盘 2.00 GB，副盘 1.00 GB',msg)

    def test_pacing_only_when_requested(self):
        with patch.dict('os.environ',MAGI2_T8_MAX_GBPS='2.5'):
            self.assertEqual(PinnedStaging().read_limit_gbps,0.)
            st=PinnedStaging('windows_nvme')
        with patch('backend.weights.time.perf_counter',side_effect=(2.01,2.04,2.20,8.025,8.04)), \
                patch('backend.weights.time.sleep') as sleep:
            st.pace_read(100_000_000,2.)
            st.pace_read(100_000_000,2.04)
            st.pace_read(100_000_000,8.)
            self.assertEqual(sleep.call_count,2)
            self.assertAlmostEqual(sleep.call_args_list[0].args[0],.03)
            self.assertAlmostEqual(sleep.call_args_list[1].args[0],.015)
            self.assertAlmostEqual(st.pace_seconds,.045)
            self.assertEqual(st.read_seconds,0.)
            self.assertEqual(st.slow_batches,0)
        msg=describe(dict(read_limit_gbps=2.5,pacing_seconds=.045,
                          staged_reads=[dict(bytes=200_000_000,seconds=.2)]))
        self.assertIn('限速 2.50 GB/s',msg)
        self.assertIn('已计入',msg)
    def test_pacing_ignores_unsafe_values(self):
        for val in ['bad','','0','-1','0.0001','nan','Inf','100']:
            with patch.dict('os.environ',MAGI2_T8_MAX_GBPS=val):
                st=PinnedStaging('windows_nvme')
                self.assertEqual(st.read_limit_gbps,0.)

    def test_no_extrapolation(self):
        report=describe(dict(seconds_sampling=20.,variants=4,steps=8,mode='time_quality',
            time_groups=[1,1,2,3,1],expert_policy='routing_medium',lora_targets=4,
            staged_reads=[dict(last_step=4,bytes=3_000_000_000,seconds=1.,slow_batches=0,slow_seconds=0.),
                          dict(last_step=8,bytes=1_000_000_000,seconds=15.,slow_batches=10,slow_seconds=14.)]))
        for s in ['20.00 秒','5.00 秒','5 轮','3 个输入','routing_medium','LoRA 匹配 4','0.25 GB/s',
                  '10 批','14.00 秒','第 8 步','不能直接']:
            self.assertIn(s,report)
        self.assertNotIn('6.00 秒',report)
    def test_resumed(self):
        msg=describe(dict(seconds_sampling=12.,variants=3,steps=3,resumed_steps=1,evaluated_steps=[1,2,3]))
        self.assertIn('从第 1 步继续',msg)
        self.assertNotIn('每条平均',msg)
        self.assertNotIn('GB/s',msg)
        self.assertNotIn('低速',describe({}))
    def test_sustained_report_throttle(self):
        st=PinnedStaging('windows_nvme')
        try:
            with self.assertLogs('backend.weights',level='INFO') as messages:
                for _ in range(68):st.account_read(64*1024**2,1.)
                st.account_read(64*1024**2,.02)
            self.assertEqual(len(messages.records),3)
            self.assertEqual(st._slow_run,0)
            self.assertEqual(st.slow_batches,68)
            self.assertEqual(st.slow_seconds,68.)
            self.assertTrue(any('仍在加载' in x for x in messages.output))
            self.assertTrue(any('此前连续' in x for x in messages.output))
        finally:st.clear()
