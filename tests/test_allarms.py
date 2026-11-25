"""The all-arms table of 25 Nov: grouping, what a row says about an arm, and a cell's flags."""
from lsae.experiments import allarms as A
from lsae.experiments import neurons


def config(kind="threshold", train="mask", correction=None, init_from=None, lr=0.1, per="neuron", correction_lr=None):
    mask = {"kind": kind, **({"per": per} if kind == "threshold" else {})}
    return {"run": {"init_from": init_from}, "optim": {"lr": lr},
            "trainable": {"mask": mask, "train": train, "correction": correction, "correction_lr": correction_lr}}


def test_the_columns_are_the_twelve_cells():
    cols = A.columns()
    assert [c[2] for c in cols] == [732, 1848, 3684, 11064, 18432, 2328, 5832, 11664, 35016, 58368, 12544, 75264]
    assert [c[1] for c in cols] == [0.02, 0.05, 0.10, 0.30, 0.50] * 2 + [0.05, 0.30]


def test_every_arm_name_falls_in_one_group_and_the_eight_untrained_masks_are_named():
    assert set(A.UNTRAINED_NAMES) == set(neurons.UNTRAINED) and len(A.UNTRAINED_NAMES) == 8
    groups = {"topk-greedy": 0, "attribution": 0, "topk-uniform-zero": 0, "M-dual-lr0.01": 1, "HC-static-lr0.8": 1, "M-fixed-x4": 1,
              "topk-uniform+scale": 2, "M-dual+scale-joint": 2, "topk-uniform+remix-lr1e-05": 3, "topk-uniform+corr-lr0.001": 4,
              "topk-uniform+rcorr-tuned": 5, "M-dual+rcorr": 6, "M-dual+rcorr-joint-t0.01-lr1e-05": 7}
    assert {arm: A.group_of(arm) for arm in groups} == groups
    assert all(A.name_of(arm) for arm in groups) and "pilot at rate 1e-05" in A.name_of("topk-uniform+remix-lr1e-05")
    ordered = sorted([(a, "") for a in groups], key=A.row_order)
    assert [A.group_of(a) for a, _ in ordered] == sorted(groups.values()) and ordered[0][0] == "topk-greedy"


def test_trained_parameters_are_counted_from_the_config():
    assert A.trained_parameters(config(), "qwen", 5000) == (24 * 4864, 0)
    assert A.trained_parameters(config(), "qwen", 0) == (0, 0)                                    # thresholds as calibrated
    assert A.trained_parameters(config(init_from="starts/x"), "gpt2", 0) == (12 * 3072, 0)       # a trained mask scored again
    assert A.trained_parameters(config(per="layer"), "qwen", 5000) == (24, 0)
    assert A.trained_parameters(config("hard_concrete"), "gpt2", 2500) == (12 * 3072, 0)
    top = dict(kind="topk_layer", train="correction")
    assert A.trained_parameters(config(**top, correction="recon_skip"), "qwen", 5000) == (0, 24 * (2 * 896 * 896 + 896))
    assert A.trained_parameters(config(**top, correction="recon"), "gpt2", 5000) == (0, 12 * (768 * 768 + 768))
    assert A.trained_parameters(config(**top, correction="linear"), "qwen15", 5000) == (0, 28 * (1536 * 1536 + 1536))
    assert A.trained_parameters(config(**top, correction="scale"), "qwen", 5000) == (0, 24 * 897)
    assert A.trained_parameters(config(train="both", correction="scale"), "gpt2", 5000) == (12 * 3072, 12 * 769)


def test_the_rate_is_the_thresholds_own_or_their_source_runs_and_the_add_ons_beside_it():
    source = config(lr=0.1)
    assert A.rate_text(config(), 5000, None) == "0.1" and A.rate_text(config(), 0, None) == "none"
    assert A.rate_text(config(init_from="starts/x", lr=0.01), 0, source) == "0.1"               # scored again: the source's rate
    assert A.rate_text(config(init_from="starts/x", lr=0.03), 200, config(lr=0.01)) == "0.01, then 0.03"
    assert A.rate_text(config(init_from="starts/x", train="correction", correction="recon_skip", lr=1e-4), 5000, source) == "0.1; add-on 0.0001"
    assert A.rate_text(config(train="both", correction="scale", correction_lr=1e-4), 5000, None) == "0.1; add-on 0.0001"
    assert A.rate_text(config("topk_layer", train="correction", correction="recon", lr=1e-5), 5000, None) == "add-on 1e-05"
    assert A.rate_text(config("hard_concrete", lr=0.8), 5000, None) == "0.8"
    assert A.threshold_rate(config("topk_layer"), 0, None) is None
    assert A.steps_text(0, 5000) == "5,000" and A.steps_text(200, 5000) == "5,000 + 200" and A.steps_text(2500, None) == "2,500"


def run(active=1000.0, matched=1000.0, rate=None):
    final = {"eval": {"active": active}}
    if matched is not None:
        final["eval_matched"] = {"active": matched}
    return {"final": final, "threshold_rate": rate}


def test_a_cells_flags():
    three = [run(), run(), run()]
    assert A.cell_flags(three, 1000, 0.1, False) == ""
    assert A.cell_flags([run()], 1000, 0.1, False) == "1"
    assert A.cell_flags([run(active=1011.0), run(), run()], 1000, 0.1, False) == "b"
    assert A.cell_flags([run(active=1009.0), run(), run()], 1000, 0.1, False) == ""
    assert A.cell_flags(three, 1000, 0.1, True) == "s"
    assert A.cell_flags([run(rate=0.1)] * 3, 1000, 0.01, False) == "r" and A.cell_flags([run(rate=0.1)] * 3, 1000, 0.1, False) == ""
    assert A.cell_flags([run(rate=0.01)] * 3, 1000, 0.01, False) == "" and A.cell_flags([run(rate=0.1)] * 3, 1000, None, False) == ""
    assert A.cell_flags([run(matched=None)] * 3, 1000, 0.1, False) == "u"
    assert A.cell_flags([run(matched=1020.0)] * 3, 1000, 0.1, False) == "x"
    assert A.cell_flags([run(active=900.0, rate=0.1)], 1000, 0.01, True, failed=True) == "1bsrf"
    assert set(A.cell_flags([run(active=900.0, rate=0.1, matched=None)], 1000, 0.01, True, failed=True)) <= set(A.FLAGS)


def test_mean_and_spread_and_counts_as_text():
    assert A.mean_spread([0.5]) == "0.5000" and A.mean_spread([0.1, 0.3], 2) == "0.20 ± 0.14"
    assert A.count_text(36864) == "36,864" and A.count_text(38557824) == "38.6M"
    assert A.run_key("nq-topk-uniform+rcorr-lr1e-05-K35016-s0") == ("nq", "topk-uniform+rcorr-lr1e-05", 35016, 0)
    assert A.run_key("c2-BatchTopK-b32-k16-s0") is None
