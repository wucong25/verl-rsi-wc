import copy
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from rsi.analyze.stage_memory import summarize, failure
from rsi.runtime.stage_telemetry import stage, wrap
from rsi.cli.recover import reserve, prepare, run
from rsi.knowledge.feedback import targets
from rsi.knowledge.evolution import EvolvingFeedbackModel
from rsi.search.physics import PhysicsPolicy
from rsi.plugins.targets.verl.qwen35 import BASE, candidates
from rsi.analyze.physics import predict
from rsi.analyze.inputs import task_id


def context():
    return json.loads((Path(__file__).resolve().parents[1]/"examples/physics-qwen35.json").read_text())


def observation(c, config, seconds=100, peak=40):
    return {"task_id":task_id(c),"config":config,"result":dict(status="ok",step_seconds=seconds,
        hbm_gib=peak,tokens=100,throughput=10,reward=.5,elapsed_seconds=500)}


def event(kind, span, device, start, name="gen", **extra):
    return dict(event=kind, span=span, pid=int(device)+1, device=device,
                time_ns=start, stage=name, **extra)


class StageRecoveryTest(unittest.TestCase):
    def test_physical_coverage_overlap_and_incomplete_spans(self):
        events = [event(k, d, d, t) for d in ("0", "1") for k,t in (("begin",0),("end",100))]
        samples = [dict(start_ns=t,end_ns=t+1,hbm_gib={"0":40,"1":42}) for t in (10,20,30)]
        result = summarize(events, samples, [0,1])
        self.assertEqual(result["stage_hbm_gib"], {"gen":42})
        mixed = events + [event("begin","other","0",5,"update_actor"),event("end","other","0",40,"update_actor")]
        self.assertEqual(summarize(mixed,samples,[0,1])["stage_hbm_gib"], {})
        # A terminated worker's interval cannot become a regression label.
        self.assertEqual(summarize(events[:-1], samples, [0,1])["stage_hbm_gib"], {})
        self.assertEqual(summarize(events, samples, [0,1,2])["stage_hbm_gib"], {})

    def test_exception_preserved_and_device_failure_is_scoped(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"RSI_STAGE_EVENTS":temp}), \
             patch("rsi.runtime.stage_telemetry.boundary", return_value={"device":"0"}):
            @wrap_for_test
            def work():
                raise RuntimeError("NPU out of memory")
            with self.assertRaisesRegex(RuntimeError, "NPU"):
                work()
            rows = [json.loads(v) for p in Path(temp).glob("*.jsonl") for v in p.read_text().splitlines()]
            self.assertEqual([r["event"] for r in rows], ["begin","error"])
            result = summarize(rows, [], [0])
            self.assertEqual(result["failures"][0]["kind"], "device_oom")
            self.assertEqual(result["failures"][0]["stage"], "parameter_load")
            generic = dict(rows[-1],message="Worker died; common causes include OOM killer")
            self.assertEqual(failure(generic)["kind"], "worker_exception")

    def test_driver_samples_cover_short_decode_without_allocator_substitution(self):
        events=[]
        for i in range(2):
            events += [event("begin",str(i),"0",i*10),
                       event("end",str(i),"0",i*10+5,sample_start_ns=i*10+3,
                             sample_end_ns=i*10+4,physical_hbm_gib=45,
                             physical_source="driver_mem_get_info",allocated_gib=12)]
        self.assertEqual(summarize(events,[],[0])["stage_hbm_gib"],{"gen":45})
        for e in events:e.pop("physical_source",None)
        self.assertEqual(summarize(events,[],[0])["stage_hbm_gib"],{})

    def test_synchronization_failure_is_not_swallowed(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ,{"RSI_STAGE_EVENTS":temp}), \
             patch("rsi.runtime.stage_telemetry.boundary",side_effect=[{"device":"0"},RuntimeError("NPU out of memory")]):
            with self.assertRaisesRegex(RuntimeError,"out of memory"):
                with stage("gen"):
                    pass
            rows=[json.loads(line) for p in Path(temp).glob("*.jsonl") for line in p.read_text().splitlines()]
            self.assertEqual([r["event"] for r in rows],["begin","error"])
            self.assertEqual(summarize(rows,[],[0])["failures"][0]["kind"],"device_oom")

    def test_measurement_timings_never_train_speed_predictor(self):
        c=context();raw=predict(c,BASE)
        result=observation(c,BASE)["result"]
        result.update(measurement_only=True,stage_hbm_gib={"gen":35},phases={"gen":10})
        self.assertEqual(targets(result,raw), {"peak":40,"memory:gen":35})
        config=candidates()[0]
        row=observation(c,config);row["result"].update(measurement_only=True,throughput=99999)
        policy=PhysicsPolicy(c,candidates(),BASE,records=[row])
        _,audit=policy.propose(observation(c,BASE)["result"])
        self.assertEqual(audit["incumbent_config"],BASE)
        self.assertTrue(any(r["config"]==config for r in audit["ranking"]))
        policy.observe(config,observation(c,config)["result"])

    def test_shared_budget_reservations_fail_closed(self):
        state={};plan={"budget":{"seconds":800}}
        p={"budget":{"trials":6,"total_seconds":1000}};done={"attempts":2,"seconds":400}
        reserve(state,plan,p,done,"a",1,300)
        with self.assertRaisesRegex(ValueError,"Existing"):
            reserve(state,plan,p,done,"a",1,300)
        with self.assertRaisesRegex(ValueError,"Shared time"):
            reserve(state,plan,p,done,"b",1,301)
        reserve(state,plan,p,done,"b",1,300)
        with self.assertRaisesRegex(ValueError,"Shared time"):
            reserve(state,plan,p,done,"c",1,1)

    def test_telemetry_path_audit_allows_only_exact_instrumenter_roots(self):
        from rsi.plugins.targets.verl.qwen35 import audit_config
        def cfg(path):
            return {"ray_kwargs":{"ray_init":{"runtime_env":{"env_vars":{"PYTHONPATH":path}}}}}
        env={"PYTHONPATH":["/source/compat","/source"]}
        audit_config(cfg("/bridge:/cann:"), cfg("/bridge:/cann:/source/compat:/source:"), {}, set(), env)
        with self.assertRaisesRegex(ValueError,"not propagated"):
            audit_config(cfg("/bridge:/cann:"),cfg("/bridge:/evil:/source/compat:/source:"),{},set(),env)

    def test_paired_telemetry_composes_with_project_already_on_pythonpath(self):
        from rsi.plugins.targets.verl import qwen35

        def config(path):
            return {"ray_kwargs": {"ray_init": {"runtime_env": {"env_vars": {"PYTHONPATH": path}}}}}

        with tempfile.TemporaryDirectory() as temp:
            stage = Path(temp)
            (stage / "baseline").mkdir()
            (stage / "baseline/resolved.yaml").write_text(json.dumps(config("/bridge:/cann:")))
            module = PurePosixPath("/source/rsi/plugins/targets/verl/qwen35.py")

            def compose(command, *, env, **kwargs):
                resolved = config("/bridge:" + env["PYTHONPATH"])
                resolved_env = resolved["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
                for override in command[4:]:
                    field, value = override.split("=", 1)
                    resolved_env[field.rsplit(".", 1)[-1]] = json.loads(value)
                (stage / "trial/resolved.yaml").write_text(json.dumps(resolved))

            def verified(_resolved):
                raise RuntimeError("compose and telemetry audit passed")

            inherited = "/source:/cann:/source/compat:/source:"
            with patch.dict(os.environ, {"PYTHONPATH": inherited}), \
                 patch.dict("sys.modules", {"yaml": SimpleNamespace(safe_load=json.loads)}), \
                 patch.object(qwen35, "Path", return_value=SimpleNamespace(resolve=lambda: module)), \
                 patch.object(qwen35, "code_snapshot", return_value={}), \
                 patch.object(qwen35.subprocess, "run", side_effect=compose):
                with self.assertRaisesRegex(RuntimeError, "compose and telemetry audit passed"):
                    qwen35.execute(stage, "trial", {}, 120, {}, allowed_fields=set(),
                                   configuration_validator=verified, telemetry="paired")

    def test_cold_and_replay_cannot_enable_ranking(self):
        c=context()
        records=[observation(c,BASE,seconds=predict(c,BASE)["step_seconds"])]
        for config in candidates()[:5]:
            model=EvolvingFeedbackModel(c,records)
            self.assertFalse(model.validation()["ranking_trusted"])
            row=observation(c,config,seconds=predict(c,config)["step_seconds"])
            row["forecast"]=model.prediction(config)
            row["forecast_origin"]="retrospective_prefix_replay"
            records.append(row)
        self.assertEqual(EvolvingFeedbackModel(c,records).validation()["prospective_rank_gate"]["samples"],0)
        policy=PhysicsPolicy(c,candidates(),BASE,records=records[1:])
        _,audit=policy.propose(records[0]["result"])
        self.assertIn("memory_transition",audit)
        self.assertFalse(audit["validation"]["ranking_trusted"])

    def test_memory_switch_rejects_worse_underprediction(self):
        model=EvolvingFeedbackModel(context(),[])
        # Local has smaller MAE but all its errors dangerously underpredict.
        model.errors=[dict(target="peak",actual=40,recorded=False,
             forecasts={"global":50,"local":35,"regime":60,"constant":60}) for _ in range(3)]
        model.scores={"peak":{"global":[10]*3,"local":[5]*3,"regime":[20]*3,"constant":[20]*3}}
        self.assertEqual(model.selection("peak")["selected"],"global")
        self.assertEqual(model.memory_validation()["all_prefix_errors"]["local"]["mean_underprediction_gib"],5)

    def test_only_new_successful_predictions_can_reenable_ranking(self):
        c=context();rows=[observation(c,BASE,seconds=predict(c,BASE)["step_seconds"])]
        rows[0]["result"]["throughput"] = 1000 / rows[0]["result"]["step_seconds"]
        for config in candidates()[:6]:
            model=EvolvingFeedbackModel(c,rows)
            if len(rows) <= 3:
                self.assertFalse(model.validation()["ranking_trusted"])
            row=observation(c,config,seconds=predict(c,config)["step_seconds"])
            row["result"]["throughput"] = 1000 / row["result"]["step_seconds"]
            row["forecast"]=model.prediction(config)
            rows.append(row)
        model=EvolvingFeedbackModel(c,rows)
        self.assertTrue(model.validation()["ranking_trusted"])
        self.assertEqual(model.validation()["prospective_rank_gate"]["samples"],6)
        self.assertGreaterEqual(model.validation()["prospective_rank_gate"]["fast_order"]["pairs"], 3)
        for row in rows[1:]:row["forecast_origin"]="retrospective_prefix_replay"
        self.assertFalse(EvolvingFeedbackModel(c,rows).validation()["ranking_trusted"])

    def test_low_step_error_cannot_override_reversed_fast_order(self):
        c = context()
        base = observation(c, BASE, seconds=predict(c, BASE)["step_seconds"])
        base["result"]["throughput"] = 1000 / base["result"]["step_seconds"]
        rows = [base]
        for config, tokens in zip(candidates()[:6], (96, 100, 99, 104, 102, 100)):
            seconds = predict(c, config)["step_seconds"]
            row = observation(c, config, seconds=seconds)
            row["result"].update(tokens=tokens, throughput=10*tokens/seconds)
            row["forecast"] = EvolvingFeedbackModel(c, rows).prediction(config)
            rows.append(row)
        validation = EvolvingFeedbackModel(c, rows).validation()
        gate = validation["prospective_rank_gate"]
        self.assertTrue(gate["step_passed"])
        self.assertGreaterEqual(gate["fast_order"]["pairs"], 3)
        self.assertFalse(gate["fast_order_passed"])
        self.assertFalse(validation["ranking_trusted"])

    def test_prepare_is_read_only_for_parent_and_launches_nothing(self):
        c=context();base=observation(c,BASE)["result"]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);parent=root/"parent";parent.mkdir()
            (parent/"intents").mkdir()
            for name in ("baseline","trial-001"):(parent/"intents"/(name+".json")).write_text("{}")
            trial=parent/"trial-001";trial.mkdir()
            row=observation(c,candidates()[0]);row["result"]["elapsed_seconds"]=100
            (trial/"observation.json").write_text(json.dumps(row))
            (root/"run-arm.sh").write_text("# frozen test launcher")
            p=dict(context=c,task_id=row["task_id"],base=BASE,history=[],space=candidates(),budget=dict(trials=6,total_seconds=3000,timeout=1500),
                   seal={"target":{"code":{},"launcher":hashlib.sha256((root/"run-arm.sh").read_bytes()).hexdigest()}})
            complete=dict(integrity=True,stop="needs_memory_measurement_or_smaller_candidates",attempts=1,seconds=600)
            for name,value in [("protocol",p),("complete",complete),("reference",base)]:
                (parent/(name+".json")).write_text(json.dumps(value))
            before={str(p):p.read_bytes() for p in parent.rglob("*") if p.is_file()}
            plan=prepare(parent,root/"new","measure_known_safe",1,1500)
            self.assertTrue(plan["measurement_only"])
            self.assertEqual(before,{str(p):p.read_bytes() for p in parent.rglob("*") if p.is_file()})
            with self.assertRaisesRegex(ValueError,"budget"):
                prepare(parent,root/"over","measure_known_safe",6,1500)
            def execute(stage,arm,config,*args,**kwargs):
                telemetry = kwargs["telemetry"]
                (stage/arm).mkdir()
                return dict(base,elapsed_seconds=10,measurement_only=telemetry,missing_stages=[],
                            stage_hbm_gib={"gen":35,"parameter_load":37,"update_actor":39} if telemetry else {})
            with patch("rsi.cli.recover.exclusive",side_effect=lambda *a:nullcontext()), \
                 patch("rsi.cli.recover.device_lease",side_effect=lambda *a:nullcontext()), \
                 patch("rsi.cli.physics.verify_stage_context"), \
                 patch("rsi.cli.recover.adapter.code_snapshot",return_value={}), \
                 patch("rsi.cli.recover.adapter.execute",side_effect=execute):
                run(root/"new",root)
                history=json.loads((root/"new/recovery-history.json").read_text())
                self.assertEqual(len(history["records"]),2)
                self.assertTrue(history["records"][-1]["result"]["measurement_only"])
                with self.assertRaisesRegex(ValueError,"duplicate"):
                    run(root/"new",root)
                from rsi.cli.efficiency import campaign_report
                child=root/"adaptive"
                with self.assertRaisesRegex(ValueError,"timeout"):
                    prepare(parent,child,"adaptive",3,2200,root/"new",2300)
                plan=prepare(parent,child,"adaptive",3,2200,root/"new",2000)
                self.assertEqual(plan["budget"]["timeout"],2000)
                self.assertEqual(plan["parent_timeout"],1500)
                rows=run(child,root)
                self.assertEqual([x["result"]["measurement_only"] for x in rows],[True,True,False])
                self.assertEqual(len({x["forecast"]["evolution"]["revision"] for x in rows}),3)
                report=campaign_report(child)
                self.assertEqual(report["attempts"],4)
                self.assertEqual(report["measurements"],3)
                self.assertEqual(report["ordering"]["pairs"],1)
                self.assertEqual(report["memory"]["gen"]["bounds"],2)
                self.assertEqual(report["verified_eligible"],3)
                self.assertEqual(report["seconds"],40)
                # A branch containing a speed retest cannot become measurement history.
                with self.assertRaisesRegex(ValueError,"Invalid previous"):
                    prepare(parent,root/"bad","adaptive",1,500,child)
            self.assertEqual(before,{str(p):p.read_bytes() for p in parent.rglob("*") if p.is_file()})


def wrap_for_test(function):
    return wrap(function,"parameter_load")


if __name__ == "__main__":
    unittest.main()
