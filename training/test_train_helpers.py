"""Tes fungsi uji & simpan di train.py (tanpa menjalankan training).

    python -m pytest training
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train  # noqa: E402


def episode(crashed=False, distance=1200.0, loop_ok=1, loop_fail=0, jump_ok=1, jump_fail=0):
    return dict(crashed=crashed, distance=distance, laps=int(distance // 1096), mean_speed=8.0,
                loop_ok=loop_ok, loop_fail=loop_fail, jump_ok=jump_ok, jump_fail=jump_fail)


def test_perfect_needs_laps_and_both_stunts():
    # kasus dari laporan: 1 loop berhasil total, 0 lompatan, 0 lap -> BUKAN sempurna
    weak = [episode(distance=300, loop_ok=int(i == 0), jump_ok=0) for i in range(20)]
    report = train.summarize(weak)
    assert report["complete"] == 0 and not report["perfect"]
    assert train.summarize([episode() for _ in range(20)])["perfect"]


def test_ranking_prefers_racing_over_standing_still():
    racing = train.summarize([episode()] * 5 + [episode(crashed=True, distance=200)] * 15)
    braking = train.summarize([episode(distance=0, loop_ok=0, jump_ok=0)] * 20)  # diam, tidak pernah nabrak
    assert braking["stalled"] == 20 and braking["complete"] == 0
    assert train.score(racing) > train.score(braking)


def test_interrupted_save_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "POLICY_PATH", tmp_path / "package_policy.npz")
    out = tmp_path / "out"
    history, best = train.prepare_output(out, "gpu", 1, "ppo.pt", fresh=False)
    assert history == [] and best is None and (out / "run_info.json").exists()

    (out / "ppo.pt").write_text("checkpoint")
    np.savez(out / "policy_latest.npz", w0=np.zeros(1))
    report = {**train.summarize([episode()] * 20), "timesteps": 100}
    best, is_best = train.record_round(out, history, report, best, lambda folder: (folder / "best_model.pt").write_text("m"))
    assert is_best and (out / "policy.npz").exists() and (out / "best_model.pt").exists()
    assert json.loads((out / "eval_history.json").read_text())[-1]["timesteps"] == 100

    history, best = train.prepare_output(out, "gpu", 1, "ppo.pt", fresh=False)  # lanjut normal
    assert len(history) == 1 and best is not None
    (out / "policy.npz").unlink()  # seolah terputus sebelum policy tersimpan
    history, best = train.prepare_output(out, "gpu", 1, "ppo.pt", fresh=False)
    assert best is None  # ronde berikutnya akan menyimpan policy lagi

    with pytest.raises(SystemExit, match="SEED"):  # NAMA_AGENT sama, SEED beda -> ditolak
        train.prepare_output(out, "gpu", 2, "ppo.pt", fresh=False)
    history, best = train.prepare_output(out, "gpu", 2, "ppo.pt", fresh=True)
    assert history == [] and json.loads((out / "run_info.json").read_text())["seed"] == 2
