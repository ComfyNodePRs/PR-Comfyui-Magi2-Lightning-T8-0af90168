"""Per-shot seeds must survive independent grids, filtering and cache reuse."""
from dataclasses import replace
import hashlib
import unittest
import torch

from backend.t8_sequence import Shots, parse_seeds, seeds_for
from backend.t8_shot_steps import StepPlan
from backend.t8_shot_cache import keys, _select


class SeedTests(unittest.TestCase):
    def setUp(self):
        self.plain = Shots(tuple((torch.full((j+1,5120),float(j)), None) for j in range(3)))
        self.named = self.plain.with_seeds("997, 4017, 23815")

    def test_numeric_text_preserves_all_unsigned_64_bits(self):
        last = (1 << 64) - 1
        for value in (f"0, -, {last}",f"0，-，{last}",f"0\n-\n{last}"):
            with self.subTest(value=value):
                assigned = parse_seeds(value, 3)
                self.assertEqual(assigned, (0, None, last))
                self.assertEqual(seeds_for(last, range(3), assigned), [0, 0, last])
        self.assertEqual(self.named.with_seeds("  ").assigned, ())
        self.assertEqual(parse_seeds("1 1 1", 3), (1, 1, 1))
        self.assertEqual(seeds_for(7, (2,0,1)),[9,7,8])

    def test_invalid_input_before_model_load(self):
        for v in ("1, 2", "1,2,3,4", "1,,3", ",2,3", "1,2,", "1,-2,3", "1,+2,3", "1,2,3.5",
                  "1, 2, 18446744073709551616", "1,2,３", "1,2,"+"0"*513, "a 1 2", True, None):
            with self.subTest(v=v), self.assertRaises(ValueError):
                self.plain.with_seeds(v)
        for invalid in ((0,1), (0,1,True),[-1,0,1],(0,1,-1),(0,1,2**64), None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Shots(self.plain.items,invalid)
        with self.assertRaises(ValueError):
            Shots().with_seeds("")

    def test_assignment_does_not_touch_input_or_copy_features(self):
        self.assertEqual(self.plain.assigned,())
        self.assertIs(self.plain.items,self.named.items)
        combined=self.named.append(torch.ones(1,5120))
        self.assertEqual(combined.assigned,(997,4017,23815,None))
        self.assertEqual(seeds_for(6,range(4),combined.assigned),[997,4017,23815,9])
        self.assertEqual(self.named.assigned,(997,4017,23815))

    def test_expansion_reorder_and_partial_hit(self):
        shots=self.plain.with_seeds("997, -, 23815")
        plan,clips=StepPlan.build(shots,"8, 16, 25","compare")
        plan,w,h=plan.spatial("-, 256x144, 192x112",256,144)
        plan.validate(clips,25,9)
        self.assertEqual(plan.seeds(1000),[997]*3+[1001]*3+[23815]*3)
        sub,subset,w,h=plan.select(clips,"8,5,1,9",w,h)
        sub.validate(subset,25,4)
        self.assertEqual(sub.seeds(1000),[23815,1001,997,23815])
        miss,missing,_,_=_select(sub,subset,[1,2],w,h)
        miss.validate(missing,16,2)
        self.assertEqual(miss.selected,(5,1))
        self.assertEqual(miss.seeds(10),[11,997])
        self.assertIs(missing.items[0][0],shots.items[1][0])

    def test_mismatched_assignments_rejected(self):
        plan,clips=StepPlan.build(self.named,"8,16","compare")
        bad=clips.with_seeds("997,998,4017,4017,23815,23815")
        with self.assertRaises(ValueError):
            plan.validate(bad,16,6)
        with self.assertRaises(ValueError):
            replace(plan,assigned=bad.assigned).validate(bad,16,6)

    def test_only_changed_shot_and_matching_variants_are_invalidated(self):
        def build(shots,layout,seed):
            steps="8, 16, 25"
            plan,clips=StepPlan.build(shots,steps,layout)
            return keys(plan,clips,256,144,seed,hashlib.sha256(b"unchanged"))
        changed=self.named.with_seeds("997, 4018, 23815")
        for layout,mask in [("per_shot",[False,True,False]),("compare",[False]*3+[True]*3+[False]*3)]:
            reference=build(self.named,layout,0)
            self.assertEqual(reference,build(self.named,layout,99))
            actual=build(changed,layout,0)
            self.assertEqual([x!=y for x,y in zip(reference,actual,strict=True)],mask)
            self.assertEqual(build(self.plain,layout,40),build(self.plain.with_seeds("40 - 42"),layout,40))
