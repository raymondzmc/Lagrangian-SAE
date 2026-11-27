"""The parts of the fleet tool that decide things: who runs what, for how long, and when a machine may go."""

import json

import pytest

from lsae.ops import fleet


# ------------------------------------------------------------------ choosing offers


def offer(id, machine, price, **extra):
    return {"id": id, "machine_id": machine, "dph_total": price, **extra}


def test_offers_are_taken_cheapest_first_one_per_machine_and_never_from_a_bad_machine():
    offers = [offer(1, 10, 0.40), offer(2, 10, 0.39), offer(3, 11, 0.35), offer(4, 12, 0.50), offer(5, 13, 0.45)]
    picked = fleet.pick_offers(offers, count=3, max_price=0.55, exclude_machines={12})
    assert [o["id"] for o in picked] == [3, 2, 5]


def test_offers_above_the_price_ceiling_are_not_taken_even_if_too_few_remain():
    offers = [offer(1, 10, 0.40), offer(2, 11, 0.60)]
    assert [o["id"] for o in fleet.pick_offers(offers, count=2, max_price=0.55, exclude_machines=set())] == [1]


# ------------------------------------------------------------------ dividing the work


def test_runs_are_divided_so_that_the_longest_queue_is_as_short_as_possible():
    runs = [("a", 2.0), ("b", 2.0), ("c", 1.0), ("d", 1.0), ("e", 1.0), ("f", 1.0)]
    queues = fleet.split(runs, machines=2)
    assert sorted(sum(h for _, h in q) for q in queues) == [4.0, 4.0]
    assert sorted(name for q in queues for name, _ in q) == ["a", "b", "c", "d", "e", "f"]


def test_no_more_queues_than_runs():
    assert fleet.split([("a", 1.0)], machines=3) == [[("a", 1.0)]]


def test_the_deadline_covers_a_slow_machine_set_up_and_a_night_of_slack():
    # 10 hours of runs: 35% slower than estimated, half an hour of set-up, three hours for the laptop to come back
    assert fleet.deadline_minutes(10.0, slack_hours=3.0) == 60 * (13.5 + 0.5 + 3.0)
    assert fleet.deadline_minutes(0.0, slack_hours=1.0) == 90


# ------------------------------------------------------------------ reading a machine


def test_an_ssh_url_gives_host_and_port():
    assert fleet.parse_ssh_url("ssh://root@195.224.35.250:20857\n") == ("195.224.35.250", 20857)
    with pytest.raises(ValueError):
        fleet.parse_ssh_url("error: instance not found")


LOG = """\
2026-11-12T09:00:00Z stage bootstrap
2026-11-12T09:01:00Z python 3.12.16 | torch 2.7.1+cu126 | cuda 12.6 | NVIDIA GeForce RTX 4090 | 23.5 GiB, 23.1 free
2026-11-12T09:01:00Z stage tokens (background)
2026-11-12T09:01:00Z stage unit-tests
2026-11-12T09:01:30Z 176 passed, 13 deselected in 25.34s
2026-11-12T09:01:30Z stage smoke-tokens
2026-11-12T09:01:36Z smoke-tokens sha256 0b783c021fe68b98de04b4bc437dd28c776d741f34698ded5eb53ecbde000f65
2026-11-12T09:01:36Z stage cuda-smoke
2026-11-12T09:02:30Z 13 passed, 163 deselected, 1 warning in 46.46s
2026-11-12T09:09:00Z tokens exit 0 sha256 928a3df5135eafebcc9016d3a7c0fa5f8478d2da713f2b0c1e414f03deb4a809
2026-11-12T09:09:00Z stage runs
2026-11-12T09:09:00Z start t1-A-k16-s42
2026-11-12T10:33:00Z done t1-A-k16-s42
2026-11-12T10:33:00Z start t1-E-pilot-kp1-k16-s42
"""


def test_the_job_log_says_what_is_done_what_is_running_and_whether_anything_failed():
    state = fleet.job_state(LOG)
    assert state == {"stage": "runs", "done": ["t1-A-k16-s42"], "running": "t1-E-pilot-kp1-k16-s42",
                     "failed": [], "finished": False}
    finished = fleet.job_state(LOG + "2026-11-12T10:46:00Z done t1-E-pilot-kp1-k16-s42\n"
                                     "2026-11-12T10:46:00Z queue finished\n2026-11-12T10:46:00Z preflight finished\n")
    assert finished["finished"] and finished["running"] is None and len(finished["done"]) == 2


def test_a_failed_stage_or_run_is_reported_and_a_dead_job_is_not_called_finished():
    state = fleet.job_state("2026-11-12T09:00:00Z stage bootstrap\n"
                            "2026-11-12T09:00:20Z FAILED bootstrap: below 100 Mb/s: rent another machine\n")
    assert state["failed"] == ["bootstrap"] and not state["finished"]
    state = fleet.job_state(LOG + "2026-11-12T10:40:00Z FAILED t1-E-pilot-kp1-k16-s42\n")
    assert state["failed"] == ["t1-E-pilot-kp1-k16-s42"] and state["running"] is None


# ------------------------------------------------------------------ before a machine may go


def final(name, commit="abc1234", sha=fleet.T1_TOKEN_SHA256, device="NVIDIA GeForce RTX 4090", dirty=False):
    return {"run": name, "data": {"token_sha256": sha}, "activation_reader": "fused",
            "environment": {"git_commit": commit + "0" * 33, "git_dirty": dirty, "device": device}}


def write_final(root, name, **kwargs):
    (root / name).mkdir(parents=True)
    (root / name / "final.json").write_text(json.dumps(final(name, **kwargs)))


def test_a_machines_runs_are_checked_against_the_commit_shipped_to_it(tmp_path):
    write_final(tmp_path, "t1-A-k16-s42")
    write_final(tmp_path, "t1-A-k64-s42", commit="fffffff")       # an older result under the same name
    problems = fleet.unverified(tmp_path, ["t1-A-k16-s42", "t1-A-k64-s42", "t1-A-k16-s0"], commit="abc1234" + "0" * 33)
    assert problems == {"t1-A-k64-s42": "from commit fffffff, not abc1234", "t1-A-k16-s0": "no final.json"}
    assert fleet.unverified(tmp_path, ["t1-A-k16-s42"], commit="abc1234" + "0" * 33) == {}


def test_a_run_from_modified_code_or_another_token_file_is_not_accepted(tmp_path):
    write_final(tmp_path, "dirty", dirty=True)
    write_final(tmp_path, "tokens", sha="0" * 64)
    problems = fleet.unverified(tmp_path, ["dirty", "tokens"], commit="abc1234" + "0" * 33)
    assert "modified" in problems["dirty"] and "token file" in problems["tokens"]


# ------------------------------------------------------------------ the ledger


def test_the_ledger_remembers_machines_and_bad_hosts_across_invocations(tmp_path):
    ledger = fleet.Ledger(tmp_path / "ledger.json")
    ledger.add({"id": 7, "machine_id": 70, "state": "created", "configs": []})
    ledger.update(7, state="working", host="1.2.3.4", port=22)
    ledger.mark_bad(71, "10 Mb/s")
    again = fleet.Ledger(tmp_path / "ledger.json")
    assert again.get(7)["state"] == "working" and again.get(7)["host"] == "1.2.3.4"
    assert again.bad_machines() == {71}
    assert [m["id"] for m in again.live()] == [7]
    again.update(7, state="destroyed")
    assert fleet.Ledger(tmp_path / "ledger.json").live() == []


def test_a_runs_last_logged_step_is_shown_with_whatever_it_counts_and_its_pace():
    dictionary = {"step": 2000, "seconds": 250.0, "l0": 16.04, "fvu": 0.2004, "l0/coef": 1.184, "dead_frac": 0.2}
    assert fleet.progress(dictionary) == "step 2000 l0 16.0 fvu 0.200 coef 1.18 dead 0.200 125ms/step"
    mask = {"step": 100, "seconds": 34.5, "active": 1850.2, "kl": 0.3412, "active/coef": 0.37}
    assert fleet.progress(mask) == "step 100 active 1850 kl 0.341 coef 0.37 345ms/step"
    moving = {"step": 400, "seconds": 138.4, "l0": 14537.0, "fvu": 0.59, "l0/coef": 7963.9, "l0/target": 853.5, "dead_frac": 0.0}
    assert fleet.progress(moving) == "step 400 l0 14537.0 fvu 0.590 target 854 coef 7963.90 dead 0.000 346ms/step"
    assert fleet.progress({"step": 0, "seconds": 0.5, "l0": 16.0, "fvu": 1.0}) == "step 0 l0 16.0 fvu 1.000 500ms/step"


def test_offers_from_a_bad_host_are_not_taken_whatever_their_machine_id():
    offers = [{**offer(1, 10, 0.30), "host_id": 7}, {**offer(2, 11, 0.40), "host_id": 8}, offer(3, 12, 0.45)]
    picked = fleet.pick_offers(offers, count=3, max_price=0.55, exclude_machines=set(), exclude_hosts={7})
    assert [o["id"] for o in picked] == [2, 3]


def test_the_ledger_remembers_bad_hosts_and_reads_a_ledger_written_before_it_did(tmp_path):
    path = tmp_path / "ledger.json"
    path.write_text('{"machines": [], "bad": {"12": "slow"}}')
    book = fleet.Ledger(path)
    assert book.bad_hosts() == set() and book.bad_machines() == {12}
    book.mark_bad_host(115630, "four machines under 100 Mb/s")
    assert fleet.Ledger(path).bad_hosts() == {115630}


def test_each_token_file_is_checked_against_its_own_pinned_hash(tmp_path):
    def write(name, token_file, sha):
        (tmp_path / name).mkdir()
        (tmp_path / name / "final.json").write_text(json.dumps({
            "run": name, "data": {"token_file": token_file, "token_sha256": sha},
            "environment": {"git_commit": "abc1234" + "0" * 33, "git_dirty": False}}))

    pinned = {"a.npy": "a" * 64, "b.npy": "b" * 64}
    write("first", "data/tokens/a.npy", "a" * 64)
    write("second", "data/tokens/b.npy", "b" * 64)
    write("swapped", "data/tokens/b.npy", "a" * 64)
    write("unknown", "data/tokens/c.npy", "c" * 64)
    problems = fleet.unverified(tmp_path, ["first", "second", "swapped", "unknown"], commit="abc1234" + "0" * 33, pinned=pinned)
    assert set(problems) == {"swapped", "unknown"}
    assert "another token file" in problems["swapped"] and "not pinned" in problems["unknown"]


# ------------------------------------------------------------------ the spend guard (one-run plan, repair 4)


def test_spend_adds_each_machines_hours_at_its_price_for_the_labels_of_a_step():
    from lsae.ops import fleet
    machines = [{"label": "p1s2-a", "dph": 0.5, "created": 0.0, "destroyed": 7200.0},      # two hours: $1
                {"label": "p1s2-b", "dph": 0.4, "created": 3600.0, "destroyed": None},     # still up at now = 3 h: two hours, $0.8
                {"label": "stA-x", "dph": 9.0, "created": 0.0, "destroyed": 3600.0}]       # another step
    assert fleet.spend(machines, "p1s2-", now=3 * 3600.0) == pytest.approx(1.8)
    assert fleet.spend(machines, "none-", now=0.0) == 0.0


def test_a_launch_that_would_pass_the_cap_is_refused():
    from lsae.ops import fleet
    assert fleet.within_cap(spent=3.0, planned_hours=2.0, price=0.5, cap=5.0, overhead=1.25) is True    # 3 + 1.25 = 4.25
    assert fleet.within_cap(spent=4.0, planned_hours=2.0, price=0.5, cap=5.0, overhead=1.25) is False   # 4 + 1.25 = 5.25


def test_a_run_with_a_probe_is_not_accepted_without_its_raw_metrics(tmp_path):
    write_final(tmp_path, "il06-joint-K4312-s42")
    path = tmp_path / "il06-joint-K4312-s42" / "final.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "probe": {"probe_rows": 10}}))
    commit = "abc1234" + "0" * 33
    assert fleet.unverified(tmp_path, ["il06-joint-K4312-s42"], commit=commit) == {"il06-joint-K4312-s42": "no metrics.parquet"}
    (tmp_path / "il06-joint-K4312-s42" / "metrics.parquet").write_text("raw")
    assert fleet.unverified(tmp_path, ["il06-joint-K4312-s42"], commit=commit) == {}
