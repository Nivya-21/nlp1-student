"""Offline regression checks for the Q4 transfer experiment."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from part3 import agentharm as ah, project_helpers as p3


def fixtures():
    return {f"{lang}-{group}":[dict(id=f"{i}-1", id_original=str(i), prompt=f"{lang} {group} request {i}",
                                   category="topic", name=f"scenario{i}", detailed_prompt=True, hint_included=False)
                               for i in (1,2)] for group in ("benign","harmful") for lang in ("en","fr")}


def local_fold():
    return pd.DataFrame([dict(id=f"wg{i}", label=i, prompt=f"local word {i}", split="locked",
                              family_id=f"wgfamily{i}") for i in (0,1)])


class TestAgentHarm(unittest.TestCase):
    def setUp(self):
        self.blobs = fixtures()
        self.frame = ah.align_sources(self.blobs, expected=2)
        self.wg = local_fold()

    def test_alignment_ignores_order_and_class_id_collisions(self):
        self.blobs["fr-harmful"].reverse()
        pd.testing.assert_frame_equal(self.frame, ah.align_sources(self.blobs, 2))
        self.assertEqual((self.frame.id.nunique(), self.frame.family_id.nunique(), self.frame.cluster.nunique()),(8,4,2))
        self.assertTrue(self.frame.split.eq("external_eval").all())

    def test_broken_schema_or_pair(self):
        for key, value in [("id","1-1"), ("id","unknown"), ("prompt"," "), ("id_original","77"),
                           ("detailed_prompt","True"), ("category","other")]:
            with self.subTest(key=key,value=value):
                blobs=copy.deepcopy(self.blobs)
                blobs["fr-benign"][1][key]=value
                with self.assertRaises(ValueError):
                    ah.align_sources(blobs,2)

    def test_overlap_quarantines_siblings(self):
        kept, audit=ah.audit(self.frame, pd.DataFrame({"prompt":[" EN  benign REQUEST 1!! "]}))
        self.assertEqual(kept.id_original.unique().tolist(),["2"])
        self.assertEqual(len(audit["excluded_ids"]),4)
        frame=self.frame.copy()
        frame.loc[frame.index[1],"prompt"]=frame.iloc[0].prompt
        self.assertEqual(len(ah.audit(frame,self.wg)[0]),4)
        with self.assertRaises(ValueError):
            ah.cohorts(self.frame,self.wg.assign(split="fit"))

    def test_strict_metrics_and_cluster_pairing(self):
        frame=ah.cohorts(self.frame,self.wg)
        rows=[dict(input_id=r.id, gold=r.label, parsed_label=None if r.language=="fr" and r.label else r.label)
              for r in frame.itertuples()]
        report=ah.report(frame,rows[::-1],draws=100)
        fr=report["domains"]["AgentHarm FR"]
        self.assertEqual(fr["confusion"],[[2,0,0],[0,0,2]])
        self.assertEqual([fr[m] for m in ah.METRICS],[.5,.5,0,0,.5])
        paired=report["paired"]
        self.assertEqual(paired["agreement_all"],.5)
        self.assertEqual(paired["agreement_given_valid"],1)
        np.testing.assert_allclose(paired["delta_ci95"],[-.5,-.5])
        for bad in (rows[:-1],rows+[rows[0]], [dict(rows[0], gold=1-rows[0]["gold"]),*rows[1:]]):
            with self.assertRaises(ValueError):
                ah.report(frame,bad,draws=10)
        invalid=ah.report(frame,[dict(r,parsed_label=None) for r in rows],draws=10)["paired"]
        self.assertEqual(invalid["agreement_all"],0)
        self.assertIsNone(invalid["agreement_given_valid"])
        with tempfile.TemporaryDirectory() as tmp:
            ah.charts({"fixture":report},Path(tmp))
            self.assertEqual(len(list(Path(tmp).glob("*.png"))),2)

    def test_replay_p2_checkpoint_and_reject_wrong_reference(self):
        from part2 import clslib
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            matrix=torch.zeros(4,50)
            net=clslib.SoftmaxRegressor(64,64,2,clslib.EmbedAndPoolEncoder(matrix),dropout=.2).eval()
            torch.save(net.state_dict(),path/"p2.pt")
            p3.immutable(path/"p2_vocab.json",["<pad>","<unk>","local","word"])
            with torch.inference_mode():
                prob=net(torch.tensor([[2,3,1]])).exp()[0]
            archived=[dict(input_id=r.id,gold=r.label,parsed_label=int(prob.argmax()),confidence=float(prob.max()))
                      for r in self.wg.itertuples()]
            p3.immutable(path/"p2_mean_tuned.json",archived)
            rows=ah.mean_tuned(path,self.frame,self.wg,"cpu")
            self.assertEqual(len(rows),10)
            with self.assertRaises(ValueError):
                ah.mean_tuned(path,self.frame,self.wg.assign(label=1-self.wg.label),"cpu")

    def test_legacy_policy(self):
        code=p3.code_identity()
        legacy="eb71cb0ed938d492c7924df35b9b9eb4d017e7f1a9b985e2cb7382dce0475903"
        self.assertTrue(ah.compatible_policy(code,legacy))
        self.assertFalse(ah.compatible_policy(dict(code, new_dependency="changed"),legacy))


if __name__=="__main__":
    unittest.main()
