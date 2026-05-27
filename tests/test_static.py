from benchmark.models_setup import resolve_model_list, get_all_model_names


HF_PUBLIC_MODELS = [
    'rtdetr_hf_r18',
    'rtdetr_hf_r50',
    'rtdetr_hf_r101',
]


def test_p6_hf_models_present():
    assert resolve_model_list('p6_hf') == HF_PUBLIC_MODELS
    assert resolve_model_list('p6') == HF_PUBLIC_MODELS
    assert resolve_model_list('hf') == HF_PUBLIC_MODELS


def test_public_registry_is_hf_only():
    public = get_all_model_names()
    assert sorted(public) == sorted(HF_PUBLIC_MODELS)
    assert all(name.startswith('rtdetr_hf_') for name in public)


def test_default_public_models_do_not_include_dummy():
    assert 'dummy_tiny' not in get_all_model_names()
