from gpu_benchmark_suite.device import get_device, is_accelerated


def test_cpu_device_always_resolves():
    info = get_device(prefer="cpu")
    assert info.device_type == "cpu"
    assert info.device.type == "cpu"


def test_auto_resolves_to_some_device():
    info = get_device(prefer="auto")
    assert info.device_type in ("cuda", "mps", "cpu")


def test_summary_contains_device_type():
    info = get_device(prefer="cpu")
    text = info.summary()
    assert "cpu" in text.lower()


def test_is_accelerated_false_for_cpu():
    info = get_device(prefer="cpu")
    assert is_accelerated(info) is False


def test_forcing_unavailable_cuda_raises(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    try:
        get_device(prefer="cuda")
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
