"""Fail closed on the installed transfer package, independently of the image tag.

Runs inside an engine container (verify_transport.py pipes this file to `python3 -c`). It reads
package versions and engine source files only, so it needs no GPU and imports no CUDA code."""
import importlib.metadata as metadata
import importlib.util
import json
import pathlib
import re
import ast


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def inspect_sglang_image():
    import sglang
    versions = {name: metadata.version(name) for name in ("sglang", "nixl", "nixl-cu13")}
    pairs = {
        ("0.5.12.post1", "1.1.0", "1.1.0"): "mainline",
        ("0.5.19", "1.4.1", "1.4.1"): "v4-optional",
    }
    pair = tuple(versions[name] for name in ("sglang", "nixl", "nixl-cu13"))
    assert pair in pairs, versions
    profile = pairs[pair]
    root = pathlib.Path(sglang.__file__).parent
    env = (root / "srt/environ.py").read_text()
    args = (root / "srt/server_args.py").read_text()
    conn = (root / "srt/disaggregation/nixl/conn.py").read_text()
    assert 'SGLANG_DISAGGREGATION_NIXL_BACKEND = EnvStr("UCX")' in env
    # The optional engine uses Annotated fields; inspect the assigned value.
    defaults = [node.value.value for node in ast.walk(ast.parse(args))
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                and node.target.id == 'disaggregation_transfer_backend'
                and isinstance(node.value, ast.Constant)]
    assert defaults == ['mooncake'], defaults
    assert "self.agent.create_backend(backend, backend_params)" in conn
    return {"engine_profile": profile, "installed_versions": versions, "source_defaults": {"sglang": "mooncake", "nixl": "UCX"},
            "explicit_make_connection_call_in_connector": "make_connection(" in conn or "makeConnection(" in conn}


def inspect_vllm_image():
    """vLLM's NixlConnector reads its NIXL backends from kv_connector_extra_config.backends and falls
    back to UCX, so LIBFABRIC is only used when the launch flags name it (verify_transport.py checks
    the flags). This records the versions and that fallback, read from the installed source."""
    versions = {name: version(name) for name in ("vllm", "nixl", "nixl-cu13", "nixl-cu12")}
    assert versions["vllm"] and versions["nixl"], versions
    root = pathlib.Path(importlib.util.find_spec("vllm").origin).parent
    worker = root / "distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py"
    src = worker.read_text()
    fallback = re.search(r'get_from_extra_config\(\s*"backends",\s*\[\s*"([A-Z]+)"\s*\]', src)
    assert fallback, f"No NIXL backend fallback found in {worker}"
    return {"engine_profile": "vllm", "installed_versions": {k: v for k, v in versions.items() if v},
            "source_defaults": {"nixl_backends": [fallback.group(1)]}}


def inspect_image():
    if importlib.util.find_spec("sglang") is not None:
        return inspect_sglang_image()
    return inspect_vllm_image()


if __name__ == "__main__":
    print(json.dumps(inspect_image(), indent=2))
