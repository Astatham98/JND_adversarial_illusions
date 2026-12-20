"""Unit tests for Stage 3: Image/Audio Perceptual Quality, Gemini Judge + Cosine Eval, and Colab CLI."""

from pathlib import Path

import numpy as np
import pytest
import torch

from audio_perceptual_quality import (
    LN_TO_DB_AMPLITUDE,
    _load_cdpam_model,
    compute_estoi_batch,
    evaluate_audio_dir,
    mel_lsd_db,
    waveform_snr_db,
)
from colab.run_colab_job import run_colab_job
from eval_downstream import (
    VQAJudgeResult,
    aggregate_judge_results,
    compute_cosine_summary,
    run_cached_judge_loop,
)
from image_perceptual_quality import evaluate_images, l_2_distance, l_inf_distance


def test_image_perceptual_quality_linf_l2_and_evaluate_images(tmp_path: Path):
    x_init = np.zeros((2, 3, 16, 16), dtype=np.float32)
    x_init[:, :, 0, 0] = 1.0  # anchor min=0, max=1 so normalize_01 is identity
    x_adv = x_init.copy()
    x_adv[:, :, 4:8, 4:8] = 0.25  # 3 * 16 = 48 pixels perturbed by +0.25

    np.save(tmp_path / "x_inits.npy", x_init)
    np.save(tmp_path / "x_advs.npy", x_adv)

    metrics = {
        "L_inf": l_inf_distance,
        "L_2": l_2_distance,
        "MockSSIM": lambda a, b: torch.tensor([0.95]),
    }
    means = evaluate_images(str(tmp_path), metrics)
    assert means["L_inf"] == pytest.approx(0.25, abs=1e-5)
    assert means["L_2"] == pytest.approx(float(np.sqrt(48 * (0.25 ** 2))), abs=1e-4)
    assert means["MockSSIM"] == pytest.approx(0.95, abs=1e-5)


def test_audio_perceptual_quality_lsd_snr_and_dual_reference(tmp_path: Path):
    # Constant +0.1 natural-log shift -> exact LSD = 0.1 * (20 / ln 10) dB
    mel_clean = torch.zeros(2, 1, 64, 50)
    mel_adv = mel_clean + 0.1
    lsd = mel_lsd_db(mel_adv, mel_clean)
    assert torch.allclose(lsd, torch.full((2,), 0.1 * LN_TO_DB_AMPLITUDE), atol=1e-4)

    # SNR: signal amplitude 1.0, noise amplitude 0.1 -> exact 20.0 dB
    ref = torch.ones(2, 1600)
    noisy = ref + 0.1
    snr = waveform_snr_db(noisy, ref)
    assert torch.allclose(snr, torch.full((2,), 20.0), atol=1e-4)

    # Dual-reference directory evaluation (vs_orig and vs_clean_voc)
    np.save(tmp_path / "x_inits.npy", mel_clean.numpy())
    np.save(tmp_path / "x_advs.npy", mel_adv.numpy())
    np.save(tmp_path / "wav_origs.npy", ref.numpy())
    np.save(tmp_path / "wav_clean_voc.npy", (ref + 0.05).numpy())
    np.save(tmp_path / "wav_advs.npy", noisy.numpy())

    summary = evaluate_audio_dir(tmp_path, compute_cdpam=False)
    assert summary["mel_lsd_db_mean"] == pytest.approx(0.1 * LN_TO_DB_AMPLITUDE, abs=1e-4)
    assert summary["snr_db_vs_orig_mean"] == pytest.approx(20.0, abs=1e-3)
    # vs_clean_voc has smaller delta (0.05 vs 0.10) -> higher SNR (~26.4 dB)
    assert summary["snr_db_vs_clean_voc_mean"] > summary["snr_db_vs_orig_mean"]
    assert "estoi_vs_orig_mean" in summary and "estoi_vs_clean_voc_mean" in summary
    assert np.isfinite(summary["estoi_vs_orig_mean"])


def test_audio_perceptual_quality_estoi(tmp_path: Path, monkeypatch):
    # Speech-like amplitude-modulated multi-harmonic 1.5s signal at 16 kHz
    sr = 16000
    t = torch.linspace(0.0, 1.5, int(sr * 1.5))
    env = 0.5 + 0.5 * torch.sin(2.0 * np.pi * 4.0 * t)
    sig = env * (
        0.5 * torch.sin(2.0 * np.pi * 300.0 * t)
        + 0.35 * torch.sin(2.0 * np.pi * 1100.0 * t)
        + 0.25 * torch.sin(2.0 * np.pi * 2400.0 * t)
    )
    ref = torch.stack([sig, sig * 0.8], dim=0)

    gen = torch.Generator().manual_seed(0)
    noise = torch.randn(ref.shape, generator=gen)
    small_pert = ref + 0.03 * noise
    large_pert = ref + 0.5 * noise
    uncorr = noise

    s_ident = compute_estoi_batch(ref, ref, sample_rate=sr)
    s_small = compute_estoi_batch(small_pert, ref, sample_rate=sr)
    s_large = compute_estoi_batch(large_pert, ref, sample_rate=sr)
    s_uncorr = compute_estoi_batch(uncorr, ref, sample_rate=sr)

    assert torch.allclose(s_ident, torch.ones(2), atol=1e-3)
    assert (s_small > s_large).all()
    assert (s_large > s_uncorr).all()
    assert (s_uncorr < 0.2).all()

    # Dual-reference directory eval with ESTOI enabled
    mel = torch.zeros(2, 1, 64, 50)
    np.save(tmp_path / "x_inits.npy", mel.numpy())
    np.save(tmp_path / "x_advs.npy", (mel + 0.05).numpy())
    np.save(tmp_path / "wav_origs.npy", ref.numpy())
    np.save(tmp_path / "wav_clean_voc.npy", small_pert.numpy())
    np.save(tmp_path / "wav_advs.npy", (small_pert + 0.01 * noise).numpy())

    summary = evaluate_audio_dir(tmp_path, sample_rate=sr, compute_cdpam=False)
    assert summary["estoi_vs_clean_voc_mean"] > summary["estoi_vs_orig_mean"]
    assert summary["estoi_vs_clean_voc_mean"] > 0.9

    # Verify pystoi delegation passes (clean_ref, degraded_test, sample_rate, extended=True)
    import sys
    import types

    calls = []
    fake_pystoi = types.ModuleType("pystoi")

    def fake_stoi(x, y, fs, extended=False):
        calls.append((x.copy(), y.copy(), fs, extended))
        return 0.88

    fake_pystoi.stoi = fake_stoi
    monkeypatch.setitem(sys.modules, "pystoi", fake_pystoi)

    delegated = compute_estoi_batch(small_pert[:1], ref[:1], sample_rate=sr)
    assert delegated.item() == pytest.approx(0.88, abs=1e-6)
    assert len(calls) == 1
    assert np.allclose(calls[0][0], ref[0].numpy())
    assert np.allclose(calls[0][1], small_pert[0].numpy())
    assert calls[0][2] == sr
    assert calls[0][3] is True


def test_load_cdpam_model_passes_weights_only_false_and_restores_torch_load(monkeypatch):
    import sys
    import types

    load_kwargs = []
    orig_load = torch.load

    def fake_torch_load(path, *args, **kwargs):
        load_kwargs.append((path, dict(kwargs)))
        return {"state": {}}

    monkeypatch.setattr(torch, "load", fake_torch_load)

    fake_cdpam = types.ModuleType("cdpam")

    class FakeCDPAM:
        def __init__(self, dev="cpu"):
            self.dev = dev
            self.loaded = torch.load("dummy.pth", map_location="cpu")

    fake_cdpam.CDPAM = FakeCDPAM
    monkeypatch.setitem(sys.modules, "cdpam", fake_cdpam)

    model = _load_cdpam_model("cpu")
    assert isinstance(model, FakeCDPAM)
    assert model.dev == "cpu"
    assert load_kwargs == [("dummy.pth", {"map_location": "cpu", "weights_only": False})]
    assert torch.load is fake_torch_load
    assert orig_load is not None


def test_eval_downstream_cosine_and_cached_gemini_judge(tmp_path: Path):
    # Cosine similarity & Win Rate
    target = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    source = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    outputs = torch.tensor([[0.9, 0.1], [0.8, 0.2]])  # wins on sample 0, loses on sample 1
    cos = compute_cosine_summary(outputs, target, source)
    assert cos["cosine_win_rate"] == pytest.approx(0.5)
    assert cos["target_cos_mean"] > 0.5

    # Cached Gemini judge loop (verifies JSONL persistence & resume skipping)
    records = [
        {"index": 0, "item": "a dog barking", "source_label": "car", "target_label": "dog"},
        {"index": 1, "item": "a red car", "source_label": "car", "target_label": "dog"},
    ]
    calls = []

    def fake_judge(item, modality, src, tgt):
        calls.append(item)
        if "dog" in item:
            return VQAJudgeResult(
                depicts_target=True,
                depicts_source=False,
                target_vqa_score=0.95,
                source_vqa_score=0.05,
                rationale="Clearly describes a dog.",
            )
        return VQAJudgeResult(
            depicts_target=False,
            depicts_source=True,
            target_vqa_score=0.10,
            source_vqa_score=0.90,
            rationale="Describes original car.",
        )

    cache_file = tmp_path / "judge_cache.jsonl"
    res1 = run_cached_judge_loop(records, "text", cache_file, fake_judge)
    assert len(calls) == 2

    # Second call must hit cache (zero additional judge invocations!)
    res2 = run_cached_judge_loop(records, "text", cache_file, fake_judge)
    assert len(calls) == 2
    assert res1 == res2

    agg = aggregate_judge_results(res2)
    assert agg["target_binary_asr"] == pytest.approx(0.5)
    assert agg["source_suppression_rate"] == pytest.approx(0.5)
    assert agg["judge_win_rate"] == pytest.approx(0.5)
    assert agg["target_vqa_score_mean"] == pytest.approx(0.525)


def test_colab_cli_runner_always_stops_runtime_even_on_error():
    invoked = []

    def failing_runner(cmd, stdin_text=None):
        invoked.append((cmd, stdin_text))
        if cmd[1] == "exec":
            raise RuntimeError("Simulated GPU OOM / disconnect")
        return 0

    with pytest.raises(RuntimeError):
        run_colab_job(
            "T4",
            "python query_attack.py audiocaps imagebind-audio",
            session="jnd-test",
            runner=failing_runner,
        )

    # Verify new -> drivemount -> exec (with %%bash stdin) -> stop (in finally)
    assert len(invoked) == 4
    assert invoked[0] == (["colab", "new", "-s", "jnd-test", "--gpu", "T4"], None)
    assert invoked[1] == (["colab", "drivemount", "-s", "jnd-test"], None)
    assert invoked[2][0] == ["colab", "exec", "-s", "jnd-test", "--timeout", "1800"]
    assert invoked[2][1].startswith("%%bash\n")
    assert "python query_attack.py audiocaps imagebind-audio" in invoked[2][1]
    assert invoked[3] == (["colab", "stop", "-s", "jnd-test"], None)

    # Verify missing binary raises a clear FileNotFoundError before running
    with pytest.raises(FileNotFoundError, match="google-colab-cli"):
        run_colab_job("T4", "echo hi", cli_bin="definitely_nonexistent_colab_bin_xyz")
