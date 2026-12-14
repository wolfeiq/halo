"""Check full menus, local-only filtering, grid prompt parity and absence of route computations."""

import ast
import inspect
import sys
import unittest

from . import unaided_controller as controller
from .delivery_data import case_candidates
from .delivery_env import DeliveryEnv
from .delivery_map import MOVES


class TestUnaided(unittest.TestCase):
    def test_controller_is_local_and_preserves_grid_prompt(self):
        imports = [n.module for n in ast.walk(ast.parse(inspect.getsource(controller))) if isinstance(n,ast.ImportFrom)]
        self.assertEqual(imports, ["delivery_map"])
        case=next(case_candidates("development",0,seed=532871))
        env=DeliveryEnv(case["map_row"],case["settings"],prompt_version="v3")
        while env.role!="carrier":
            env.step(env.reference_action())
        obs=env.observe()
        raw=[obs["messages"][0],{"role":"user","content":obs["messages"][1]["content"].split("\nMoves already refused")[0]}]
        hits=[]
        def audit(frame,event,arg):
            if event=="call" and (frame.f_code.co_name in {"route","route_move_menu","distances_to","_distances","reference_action","accepted_carrier_moves"} or frame.f_globals.get("__name__","").endswith("native_carrier")):
                hits.append(frame.f_code.co_name)
        old=sys.getprofile()
        sys.setprofile(audit)
        try:
            def turn(mode,visited):
                return controller.prepare_turn("carrier",raw,visited,{},mode=mode)
            full=turn("raw",[env.cell])
            masked=turn("mask",[env.cell])
            guarded=turn("guard",[env.cell])
            self.assertEqual(full["allowed_actions"],list("NESW"))
            self.assertEqual(full["messages"],obs["messages"])
            self.assertEqual(guarded,masked)
            local=masked["allowed_actions"]
            self.assertTrue(local)
            self.assertLess(len(local),4)
            self.assertGreater(len(local),1)
            neighbors=[(env.cell[0]+MOVES[m][0],env.cell[1]+MOVES[m][1]) for m in local]
            self.assertEqual(turn("guard",[neighbors[0],env.cell])["allowed_actions"],local[1:])
            all_visited=turn("guard",[*neighbors,env.cell])
            self.assertTrue(all_visited["revisit_fallback"])
            self.assertEqual(all_visited["allowed_actions"],local)
        finally:
            sys.setprofile(old)
        self.assertEqual(hits,[])

if __name__=="__main__":
    unittest.main()
