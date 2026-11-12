"""A run is one YAML file. The schema rejects anything it does not know."""

import pytest
import yaml
from pydantic import ValidationError

from lsae.config import RunConfig, load_config


def test_a_complete_config_validates(config_dict):
    cfg = RunConfig.model_validate(config_dict)
    assert cfg.trainable.n_latents == 64
    assert cfg.objective.terms[0].controller.kind == "dual_ascent"
    assert cfg.n_steps == 16  # 64 contexts / 4 per batch


def test_an_unknown_key_is_an_error_at_any_depth(config_dict):
    config_dict["trainable"]["activation"]["bandwith"] = 0.1  # misspelt
    with pytest.raises(ValidationError, match="bandwith"):
        RunConfig.model_validate(config_dict)
    config_dict["trainable"]["activation"].pop("bandwith")
    config_dict["wandb_project"] = "x"
    with pytest.raises(ValidationError, match="wandb_project"):
        RunConfig.model_validate(config_dict)


def test_a_missing_value_is_an_error_not_a_default(config_dict):
    del config_dict["objective"]["terms"][0]["controller"]["cap"]
    with pytest.raises(ValidationError, match="cap"):
        RunConfig.model_validate(config_dict)


def test_the_activation_kind_selects_its_own_fields(config_dict):
    config_dict["trainable"]["activation"] = {"kind": "topk", "k": 4}
    config_dict["trainable"]["calibration"] = None
    config_dict["objective"]["terms"] = []
    cfg = RunConfig.model_validate(config_dict)
    assert cfg.trainable.activation.k == 4
    config_dict["trainable"]["activation"] = {"kind": "topk", "k": 4, "bandwidth": 0.01}
    with pytest.raises(ValidationError):
        RunConfig.model_validate(config_dict)


def test_calibration_is_refused_for_activations_without_thresholds(config_dict):
    config_dict["trainable"]["activation"] = {"kind": "topk", "k": 4}
    with pytest.raises(ValidationError, match="calibration"):
        RunConfig.model_validate(config_dict)


def test_splits_must_not_overlap(config_dict):
    config_dict["data"]["val"] = [60, 72]
    with pytest.raises(ValidationError, match="overlap"):
        RunConfig.model_validate(config_dict)


def test_training_cannot_ask_for_more_contexts_than_the_split_holds(config_dict):
    config_dict["optim"]["train_contexts"] = 65
    with pytest.raises(ValidationError, match="train"):
        RunConfig.model_validate(config_dict)


def test_load_and_dump_round_trip(tmp_path, config_dict):
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config_dict))
    cfg = load_config(path)
    assert RunConfig.model_validate(cfg.to_dict()) == cfg


def test_the_data_order_seed_is_part_of_the_config(config_dict):
    assert RunConfig.model_validate(config_dict).data.order_seed is None
    config_dict["data"]["order_seed"] = 7
    assert RunConfig.model_validate(config_dict).data.order_seed == 7
    del config_dict["data"]["order_seed"]
    with pytest.raises(ValidationError, match="order_seed"):
        RunConfig.model_validate(config_dict)


def test_the_token_files_hash_is_part_of_the_config(config_dict):
    assert RunConfig.model_validate(config_dict).data.token_sha256 is None  # an explicit null: not checked
    digest = "0b783c021fe68b98de04b4bc437dd28c776d741f34698ded5eb53ecbde000f65"
    config_dict["data"]["token_sha256"] = digest
    assert RunConfig.model_validate(config_dict).data.token_sha256 == digest
    config_dict["data"]["token_sha256"] = "0b783c02"  # not a sha256
    with pytest.raises(ValidationError, match="token_sha256"):
        RunConfig.model_validate(config_dict)
    config_dict["data"].pop("token_sha256")  # and it cannot be left out
    with pytest.raises(ValidationError, match="token_sha256"):
        RunConfig.model_validate(config_dict)
