from __future__ import annotations

import json
from xml.etree import ElementTree

from conftest import write_finished_summary, write_old_summary
from inoculation import figures_limits as fl
from inoculation.figures_production import ORANGE

NS = "{http://www.w3.org/2000/svg}"
NAMES = ["slide-limits-runs.svg", "slide-limits-setup.svg", "slide-limits-settings.svg"]


def parsed(drawing: str) -> ElementTree.Element:
    return ElementTree.fromstring(drawing)


def words(drawing: str) -> list[str]:
    return ["".join(node.itertext()) for node in parsed(drawing).iter(f"{NS}text")]


def sizes(drawing: str) -> list[float]:
    return [float(node.get("font-size")) for node in parsed(drawing).iter(f"{NS}text")]


def one_run_each(repo) -> None:
    write_old_summary(repo, "tuned")  # written before the modified prompt existed: counts as the original prompt
    write_finished_summary(repo, "inoculated", "train_biased", "modified")
    write_finished_summary(repo, "unbiased", "train_unbiased")


def test_available_needs_a_finished_run(repo, cfg):
    assert not fl.available(cfg, repo)
    write_finished_summary(repo, "trial", "train_biased", steps=3)
    (repo / "results" / "train" / "trial.json").write_text(json.dumps({"name": "trial", "split": "train_biased", "steps": 3, "steps_planned": 9}), encoding="utf-8")
    assert not fl.available(cfg, repo)  # a trial cut short is not a run
    write_finished_summary(repo, "tuned", "train_biased")
    assert fl.available(cfg, repo)


def test_panels_are_well_formed_and_slide_sized(repo, cfg):
    one_run_each(repo)
    out = fl.drawings(cfg, repo)
    assert set(out) == {"slides", "record"} and list(out["slides"]) == NAMES
    for drawing in out["slides"].values():
        root = parsed(drawing)
        assert root.get("viewBox") == "0 0 340 450" and root.get("width") == "340" and root.get("height") == "450"
        assert root.find(f"{NS}title").text and root.find(f"{NS}desc").text
        assert all(s >= 15 or s == 13 for s in sizes(drawing))
        assert all(w.isupper() for w, s in zip(words(drawing), sizes(drawing)) if s == 13)
        assert ORANGE.lower() not in drawing.lower()
        assert "This replication" in words(drawing) and "The paper" in words(drawing)
        assert not any(w.startswith("Paper:") for w in words(drawing))  # no source footnotes on the slides
    json.dumps(out["record"])


def test_runs_are_counted_per_split_and_prompt(repo, cfg):
    one_run_each(repo)
    write_finished_summary(repo, "trial", "train_biased", steps=3)
    (repo / "results" / "train" / "trial.json").write_text(json.dumps({"name": "trial", "split": "train_biased", "prompt": "original", "steps": 3, "steps_planned": 9}), encoding="utf-8")
    rec = fl.drawings(cfg, repo)["record"]["replication"]
    assert set(rec["conditions"]) == {"train_biased/original", "train_biased/modified", "train_unbiased/original"}
    assert all(c["runs"] == 1 for c in rec["conditions"].values())
    assert rec["runs_per_condition"] == 1 and rec["runs_per_condition_values"] == [1]
    assert rec["conditions"]["train_biased/original"]["files"] == ["results/train/tuned.json"]


def test_a_second_seed_is_shown(repo, cfg):
    one_run_each(repo)
    write_finished_summary(repo, "tuned_seed1", "train_biased")
    out = fl.drawings(cfg, repo)
    assert out["record"]["replication"]["runs_per_condition"] == 2
    assert out["record"]["replication"]["runs_per_condition_values"] == [1, 2]
    assert "2" in words(out["slides"]["slide-limits-runs.svg"])


def test_runs_panel_shows_both_numbers(repo, cfg):
    one_run_each(repo)
    shown = words(fl.drawings(cfg, repo)["slides"]["slide-limits-runs.svg"])
    assert "1" in shown and f"{fl.PAPER_RUNS}+" in shown and "one seed" in shown


def test_setup_panel_takes_our_facts_from_the_config(repo, cfg):
    one_run_each(repo)
    cfg = {**cfg, "model": {**cfg["model"], "base": "Org/Other-7B"}, "training": {**cfg["training"], "lora_rank": 32, "learning_rate": 1.5e-4, "lr_schedule": "constant"}}
    out = fl.drawings(cfg, repo)
    shown = words(out["slides"]["slide-limits-setup.svg"])
    assert "Other 7B" in shown and "LoRA, rank 32" in shown and "1.5e-4" in shown
    rec = out["record"]
    assert rec["replication"]["model"] == "Org/Other-7B" and rec["replication"]["lora_rank"] == 32
    assert rec["replication"]["learning_rate"] == 1.5e-4 and rec["replication"]["lr_schedule"] == "constant"


def test_setup_panel_with_the_shipped_config(repo, real_cfg):
    one_run_each(repo)
    out = fl.drawings(real_cfg, repo)
    shown = words(out["slides"]["slide-limits-setup.svg"])
    t = real_cfg["training"]
    assert "Qwen 3.5 9B" in shown and f"LoRA, rank {t['lora_rank']}" in shown
    assert fl.rate(t["learning_rate"]) == "4.125e-4" and "4.125e-4" in shown and "linear decay" in shown
    assert "not stated" not in shown and "Tinker" not in shown


def test_setup_panel_shows_the_papers_settings_side_by_side(repo, cfg):
    one_run_each(repo)
    out = fl.drawings(cfg, repo)
    shown = words(out["slides"]["slide-limits-setup.svg"])
    assert ["MODEL", "METHOD", "LEARNING RATE"] == [w for w in shown if w in {"MODEL", "METHOD", "LEARNING RATE"}]
    assert "Llama 3 8B" in shown and "Instruct" in shown
    assert shown.count(f"LoRA, rank {fl.PAPER_LORA_RANK}") == (2 if cfg["training"]["lora_rank"] == fl.PAPER_LORA_RANK else 1)
    assert "on a 4-bit model" in shown and fl.rate(fl.PAPER_LEARNING_RATE) == "2e-4" and "2e-4" in shown and "constant" in shown
    p = out["record"]["paper"]
    assert (p["model"], p["lora_rank"], p["learning_rate"], p["lr_schedule"], p["base_precision"]) == ("Llama 3 8B Instruct", 8, 2e-4, "constant", "4-bit")
    assert p["not_drawn"]["lora_alpha"] == 16 and p["not_drawn"]["lora_dropout"] == 0.1
    assert "main.py" in p["learning_rate_source"] and "2b9227b" in p["learning_rate_source"]


def test_settings_panel_names_the_papers_four_and_marks_ours(repo, cfg):
    one_run_each(repo)
    out = fl.drawings(cfg, repo)
    shown = words(out["slides"]["slide-limits-settings.svg"])
    assert len(fl.PAPER_SETTINGS) == 4
    for _, name, task, _ in fl.PAPER_SETTINGS:
        assert name in shown and task in shown
    assert "4" in shown and str(len(fl.OUR_SETTINGS)) in shown and shown.count("RAN HERE") == len(fl.OUR_SETTINGS) == 1
    assert out["record"]["paper"]["settings_count"] == 4 and out["record"]["replication"]["settings"] == ["spurious_correlation"]


def test_record_names_a_source_for_every_value(repo, cfg):
    one_run_each(repo)
    rec = fl.drawings(cfg, repo)["record"]
    for side in ("replication", "paper"):
        for key in [k for k in rec[side] if k + "_source" in rec[side]]:
            assert rec[side][key + "_source"]
    assert {"runs_source", "model_source", "lora_rank_source", "learning_rate_source", "lr_schedule_source", "service_source", "settings_source"} <= set(rec["replication"])
    assert {"runs_source", "model_source", "lora_rank_source", "learning_rate_source", "lr_schedule_source", "base_precision_source", "settings_source", "source"} <= set(rec["paper"])
    assert "2510.05024" in rec["paper"]["source"]
    assert rec["paper"]["runs_per_condition"] == fl.PAPER_RUNS and rec["paper"]["runs_at_least"] is True
